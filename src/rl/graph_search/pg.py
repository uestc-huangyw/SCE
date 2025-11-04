"""
 Copyright (c) 2018, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
 
 Policy gradient (REINFORCE algorithm) training and inference.
"""
import torch
from src.learn_framework import LFramework
import src.rl.graph_search.beam_search as search
import src.utils.ops as ops
from src.utils.ops import int_fill_var_cuda, var_cuda, zeros_var_cuda
from src.utils import ops
import numpy as np
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


class PolicyGradient(LFramework):
    def __init__(self, args, kg, pn):
        super(PolicyGradient, self).__init__(args, kg, pn)
        self.gpu = self.args.gpu
        # Training hyperparameters
        self.pn = pn
        self.relation_only = args.relation_only
        self.use_action_space_bucketing = args.use_action_space_bucketing
        self.num_rollouts = args.num_rollouts  # num of episode
        self.num_rollout_steps = args.num_rollout_steps  # max path length
        self.baseline = args.baseline
        self.beta = args.beta  # entropy regularization parameter
        self.gamma = args.gamma  # shrinking factor
        self.action_dropout_rate = args.action_dropout_rate
        self.action_dropout_anneal_factor = args.action_dropout_anneal_factor  # dropout
        self.action_dropout_anneal_interval = args.action_dropout_anneal_interval  
        # Inference hyperparameters
        self.beam_size = args.beam_size
        # Analysis
        self.path_types = dict()
        self.num_path_types = 0

        # reasonable reward
        self.ent_embed = self.kg.entity_embeddings
        self.rel_embed = self.kg.relation_embeddings
        # witght
        self.a1 = self.args.a1  # relation local weight
        self.a2 = self.args.a2  # entity local weight
        self.b = self.args.b  # b * rc + (1-b) * ec
        #
        self.a = 0.15
        self.r_sc_score = 0  # relation semantic consistency score
        self.e_sc_score = 0  # entity semantic consistency score
        self.epoch = None
        self.consistency_reward = 0

    def reward_fun(self, e1, r, e2, pred_e2):
        return (pred_e2 == e2).float()

    def loss(self, mini_batch, epoch_id):

        def stablize_reward(r):
            r_2D = r.view(-1, self.num_rollouts)
            if self.baseline == 'avg_reward':
                stabled_r_2D = r_2D - r_2D.mean(dim=1, keepdim=True)
            elif self.baseline == 'avg_reward_normalized':
                stabled_r_2D = (r_2D - r_2D.mean(dim=1, keepdim=True)) / (r_2D.std(dim=1, keepdim=True) + ops.EPSILON)
            else:
                raise ValueError('Unrecognized baseline function: {}'.format(self.baseline))
            stabled_r = stabled_r_2D.view(-1)
            return stabled_r

        def find_decreasing_columns(matrix):
            diffs = np.diff(matrix.cpu().detach().numpy(), axis=0)
            decreasing_scores = []

            for col_diffs in diffs.T:
                decreasing_count = np.sum(col_diffs <= 0)
                decreasing_score = np.exp(decreasing_count) / np.exp(col_diffs.size)
                decreasing_score = max(decreasing_score, self.a)
                decreasing_scores.append(decreasing_score)

            return torch.tensor(decreasing_scores, device=matrix.device)


        def relation_consistency():
            entity_embed_trace = output['entity_embed_trace']
            es = entity_embed_trace[0]
            eo = entity_embed_trace[-1]

            relation_embed = output['relation_embed_trace']
            rq = relation_embed[0]
            rs = relation_embed[1]
            rb = relation_embed[2:]

            es_eo_diff = es.unsqueeze(0) + torch.stack(rb) - eo.unsqueeze(0)
            dist_score = torch.norm(es_eo_diff, dim=2)

            if self.args.use_path_info:
                path_info = self.pn.W_r(torch.cat(rb, dim=1))
                rq += path_info

            local_sim = torch.stack([(torch.cosine_similarity(rq, r, dim=1) + 1) / 2 for r in rb])

            global_closeness = find_decreasing_columns(dist_score)
            r_sc_score = self.a1 * local_sim + (1-self.a1) * global_closeness

            return r_sc_score

        def entity_consistency():
            relation_embed = output['relation_embed_trace']
            rq = relation_embed[0]
            entity_embed_trace = output['entity_embed_trace']
            es = entity_embed_trace[0]
            eo = entity_embed_trace[-1]
            eT = entity_embed_trace[-2]
            eb = entity_embed_trace[1:-2]

            if self.args.use_path_info:
                tmp = torch.cat([es] + eb, dim=1)
                path_info = self.pn.W_e(tmp)
                eT += path_info

            dist1 = es + rq
            dist_score = torch.norm(dist1.unsqueeze(0) - torch.stack(eb + [eT]), dim=2)

            local_sim = torch.stack([(torch.cosine_similarity(eT, e, dim=1) + 1) / 2 for e in eb] + [(torch.cosine_similarity(eT, eo, dim=1) + 1) / 2])

            global_closeness = find_decreasing_columns(dist_score)
            e_sc_score = self.a2 * local_sim + (1 - self.a2) * global_closeness

            return e_sc_score

        e1, e2, r = self.format_batch(mini_batch, num_tiles=self.num_rollouts) 
        output = self.rollout(e1, r, e2, num_steps=self.num_rollout_steps)
        # Compute policy gradient loss
        pred_e2 = output['pred_e2']
        log_action_probs = output['log_action_probs']
        action_entropy = output['action_entropy']
        # Compute discounted reward
        final_reward = self.reward_fun(e1, r, e2, pred_e2)

        # Compute reasonable reward Rr
        if self.args.rel:
            self.r_sc_score = relation_consistency()
            self.consistency_reward = self.r_sc_score
        if self.args.ent:
            self.e_sc_score = entity_consistency()
            self.consistency_reward = self.e_sc_score
        if self.args.rel and self.args.ent:
            self.consistency_reward = self.b * self.r_sc_score + (1 - self.b) * self.e_sc_score

        # compute final reward (Rs)
        if self.baseline != 'n/a':
            final_reward = stablize_reward(final_reward)
        cum_discounted_rewards = [0] * self.num_rollout_steps  # [0,0,0]
        cum_discounted_rewards[-1] = final_reward  # [0,0,final_reward]

        R = 0
        R_sum, Rs_sum, Rr_sum = 0, 0, 0
        R_rel_sum, R_ent_sum = 0, 0
        for i in range(self.num_rollout_steps - 1, -1, -1):  # 2 1 0
            Rs = self.gamma * R + cum_discounted_rewards[i]  # reward shaping
            Rs = Rs.view(1, -1)

            R_consistency = self.consistency_reward[i] * Rs  # embedding reward
            Rr = R_consistency
            R = Rs + Rr

            cum_discounted_rewards[i] = R
            # cum_discounted_rewards = [y^2 * final_reward, y * final_reward, final_reward]

            R_sum += torch.mean(R).item()
            Rs_sum += torch.mean(Rs).item()
            Rr_sum += torch.mean(Rr).item()
            if self.args.rel:
                R_rel_sum += torch.mean(self.r_sc_score[i] * Rs).item()
            if self.args.ent:
                R_ent_sum += torch.mean(self.e_sc_score[i] * Rs).item()

        # Compute policy gradient
        pg_loss, pt_loss = 0,0
        for i in range(self.num_rollout_steps):
            log_action_prob = log_action_probs[i]
            pg_loss += -cum_discounted_rewards[i] * log_action_prob
            pt_loss += -cum_discounted_rewards[i] * torch.exp(log_action_prob)

        # Entropy regularization
        entropy = torch.cat([x.unsqueeze(1) for x in action_entropy], dim=1).mean(dim=1)
        pg_loss = (pg_loss - entropy * self.beta).mean()
        pt_loss = (pt_loss - entropy * self.beta).mean()

        loss_dict = {}
        loss_dict['model_loss'] = pg_loss
        loss_dict['print_loss'] = float(pt_loss)
        loss_dict['reward'] = final_reward
        loss_dict['entropy'] = float(entropy.mean())
        ##############################################
        loss_dict['R_sum'] = R_sum
        loss_dict['Rs_sum'] = Rs_sum
        loss_dict['Rr_sum'] = Rr_sum
        loss_dict['R_rel_sum'] = R_rel_sum
        loss_dict['R_ent_sum'] = R_ent_sum
        ##############################################
        if self.run_analysis:
            fn = torch.zeros(final_reward.size())
            for i in range(len(final_reward)):
                if not final_reward[i]:
                    if int(pred_e2[i]) in self.kg.all_objects[int(e1[i])][int(r[i])]:
                        fn[i] = 1
            loss_dict['fn'] = fn

        return loss_dict

    def rollout(self, e_s, q, e_t, num_steps, visualize_action_probs=False):
        """
        Perform multi-step rollout from the source entity conditioned on the query relation.
        :param pn: Policy network.
        :param e_s: (Variable:batch) source entity indices.
        :param q: (Variable:batch) query relation indices.
        :param e_t: (Variable:batch) target entity indices.
        :param kg: Knowledge graph environment.
        :param num_steps: Number of rollout steps.
        :param visualize_action_probs: If set, save action probabilities for visualization.
        :return pred_e2: Target entities reached at the end of rollout.
        :return log_path_prob: Log probability of the sampled path.
        :return action_entropy: Entropy regularization term.
        """
        assert (num_steps > 0)
        kg, pn = self.kg, self.mdl

        # Initialization
        log_action_probs = []
        action_entropy = []
        r_s = int_fill_var_cuda(e_s.size(), kg.dummy_start_r)
        seen_nodes = int_fill_var_cuda(e_s.size(), kg.dummy_e).unsqueeze(1)
        path_components = []

        path_trace = [(r_s, e_s)]
        relation_embed_trace = [self.rel_embed(q),self.rel_embed(r_s)]
        entity_embed_trace = [self.ent_embed(e_s)]
        #entity_trace = [e_t]
        #relation_trace = [r_s]

        pn.initialize_path((r_s, e_s), kg)

        for t in range(num_steps):
            last_r, e = path_trace[-1]
            obs = [e_s, q, e_t, t==(num_steps-1), last_r, seen_nodes]
            db_outcomes, inv_offset, policy_entropy = pn.transit(
                e, obs, kg, use_action_space_bucketing=self.use_action_space_bucketing)
            sample_outcome = self.sample_action(db_outcomes, inv_offset)
            action = sample_outcome['action_sample']
            pn.update_path(action, kg)
            action_prob = sample_outcome['action_prob']
            log_action_probs.append(ops.safe_log(action_prob))
            action_entropy.append(policy_entropy)
            seen_nodes = torch.cat([seen_nodes, e.unsqueeze(1)], dim=1)

            path_trace.append(action)
            relation_embed_trace.append(self.rel_embed(action[0]))
            entity_embed_trace.append(self.ent_embed(action[1]))
            #entity_trace.append(action[1])
            #relation_trace.append([action[0]])

            # triple_id_trace.append( [e.cpu().numpy(), action[1].cpu().numpy(), action[0].cpu().numpy()] )

            if visualize_action_probs:
                top_k_action = sample_outcome['top_actions']
                top_k_action_prob = sample_outcome['top_action_probs']
                path_components.append((e, top_k_action, top_k_action_prob))

        pred_e2 = path_trace[-1][1]
        self.record_path_trace(path_trace)

        entity_embed_trace.append(self.ent_embed(e_t))
        return {
            'pred_e2': pred_e2,
            'log_action_probs': log_action_probs,
            'action_entropy': action_entropy,
            'path_trace': path_trace,
            'path_components': path_components,
            'relation_embed_trace': relation_embed_trace,
            'entity_embed_trace': entity_embed_trace,
            #'entity_trace' : entity_trace,
            #'relation_trace': relation_trace,
        }

    def sample_action(self, db_outcomes, inv_offset=None):
        """
        Sample an action based on current policy.
        :param db_outcomes (((r_space, e_space), action_mask), action_dist):
                r_space: (Variable:batch) relation space
                e_space: (Variable:batch) target entity space
                action_mask: (Variable:batch) binary mask indicating padding actions.
                action_dist: (Variable:batch) action distribution of the current step based on set_policy
                    network parameters
        :param inv_offset: Indexes for restoring original order in a batch.
        :return next_action (next_r, next_e): Sampled next action.
        :return action_prob: Probability of the sampled action.
        """

        def apply_action_dropout_mask(action_dist, action_mask):
            if self.action_dropout_rate > 0:
                rand = torch.rand(action_dist.size())
                action_keep_mask = var_cuda(rand > self.action_dropout_rate).float()
                # There is a small chance that that action_keep_mask is accidentally set to zero.
                # When this happen, we take a random sample from the available actions.
                # sample_action_dist = action_dist * (action_keep_mask + ops.EPSILON)
                sample_action_dist = \
                    action_dist * action_keep_mask + ops.EPSILON * (1 - action_keep_mask) * action_mask + ops.EPSILON
                return sample_action_dist
            else:
                return action_dist

        def sample(action_space, action_dist):
            sample_outcome = {}
            ((r_space, e_space), action_mask) = action_space
            sample_action_dist = apply_action_dropout_mask(action_dist, action_mask)
            idx = torch.multinomial(sample_action_dist, 1, replacement=True)
            next_r = ops.batch_lookup(r_space, idx)
            next_e = ops.batch_lookup(e_space, idx)
            action_prob = ops.batch_lookup(action_dist, idx)
            sample_outcome['action_sample'] = (next_r, next_e)
            sample_outcome['action_prob'] = action_prob
            return sample_outcome

        if inv_offset is not None:
            next_r_list = []
            next_e_list = []
            action_dist_list = []
            action_prob_list = []
            for action_space, action_dist in db_outcomes:
                sample_outcome = sample(action_space, action_dist)
                next_r_list.append(sample_outcome['action_sample'][0])
                next_e_list.append(sample_outcome['action_sample'][1])
                action_prob_list.append(sample_outcome['action_prob'])
                action_dist_list.append(action_dist)
            next_r = torch.cat(next_r_list, dim=0)[inv_offset]
            next_e = torch.cat(next_e_list, dim=0)[inv_offset]
            action_sample = (next_r, next_e)
            action_prob = torch.cat(action_prob_list, dim=0)[inv_offset]
            sample_outcome = {}
            sample_outcome['action_sample'] = action_sample
            sample_outcome['action_prob'] = action_prob
        else:
            sample_outcome = sample(db_outcomes[0][0], db_outcomes[0][1])

        return sample_outcome

    def predict(self, mini_batch, verbose=False):
        # mini_batch [batch_size, 3(e1,e2,r)]
        kg, pn = self.kg, self.mdl
        e1, e2, r = self.format_batch(mini_batch)
        beam_search_output = search.beam_search(
            pn, e1, r, e2, kg, self.num_rollout_steps, self.beam_size)
        pred_e2s = beam_search_output['pred_e2s']  # [mini_batch, beam_size]
        pred_e2_scores = beam_search_output['pred_e2_scores']  # [mini_batch, beam_size] 

        # list:[tuple0, tuple1, tuple2, tuple3]
        #     tuple0: (es, q, et) —— es,eq,et = [batch_size]
        #     tuple1: (r1, e1, score) —— r1, e1, score = [batch_size, 220]
        if not self.args.eval_by_relation_type and'WD15K' in self.args.data_dir and self.args.inference and 'point' in self.args.model:
            root = [0] * len(e1)
            full_root = [0] * len(e1)
            # print inference paths
            search_traces = beam_search_output['search_traces']
            output_beam_size = min(self.beam_size, pred_e2_scores.shape[1])
            for i in range(len(e1)):
                max_score = -1e7
                for j in range(output_beam_size):
                    ind = i * output_beam_size + j
                    if pred_e2s[i][j] == kg.dummy_e:
                        break
                    search_trace = []  # [(r0,es), (r1,e1) ……]
                    for k in range(len(search_traces)):
                        search_trace.append((int(search_traces[k][0][ind]), int(search_traces[k][1][ind])))
                    if (mini_batch[i][1] == search_trace[3][1]) and (max_score < float(pred_e2_scores[i][j])):
                        max_score = float(pred_e2_scores[i][j])
                        root[i] = f'{search_trace[1][0]}-{search_trace[2][0]}-{search_trace[3][0]}'

        with torch.no_grad():
            pred_scores = zeros_var_cuda([len(e1), kg.num_entities])
            for i in range(len(e1)):
                pred_scores[i][pred_e2s[i]] = torch.exp(pred_e2_scores[i])
        if not self.args.eval_by_relation_type and'WD15K' in self.args.data_dir and self.args.inference and 'point' in self.args.model:
            return pred_scores, root
        return pred_scores

    def record_path_trace(self, path_trace):
        path_length = len(path_trace)
        flattened_path_trace = [x for t in path_trace for x in t]
        path_trace_mat = torch.cat(flattened_path_trace).reshape(-1, path_length)
        path_trace_mat = path_trace_mat.data.cpu().numpy()

        for i in range(path_trace_mat.shape[0]):
            path_recorder = self.path_types
            for j in range(path_trace_mat.shape[1]):
                e = path_trace_mat[i, j]
                if not e in path_recorder:
                    if j == path_trace_mat.shape[1] - 1:
                        path_recorder[e] = 1
                        self.num_path_types += 1
                    else:
                        path_recorder[e] = {}
                else:
                    if j == path_trace_mat.shape[1] - 1:
                        path_recorder[e] += 1
                path_recorder = path_recorder[e]
