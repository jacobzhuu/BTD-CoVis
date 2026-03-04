import torch
import torch.nn as nn
import numpy as np
from base.seq_recommender import SequentialRecommender
from util.conf import OptionConf
from util.sampler import next_batch_sequence
from model.sequential.SASRec import SASRec_Model
from util.loss_torch import l2_reg_loss, InfoNCE, batch_softmax_loss
from data.augmentor import SequenceAugmentor


# Paper: Contrastive Learning for Sequential Recommendation, ICDE'22

class CL4SRec(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super(CL4SRec, self).__init__(conf, training_set, test_set)
        args = OptionConf(self.config['CL4SRec'])
        block_num = int(args['-n_blocks'])
        drop_rate = float(args['-drop_rate'])
        head_num = int(args['-n_heads'])
        self.aug_type = int(args['-aug_type'])
        self.aug_rate = float(args['-aug_rate'])
        self.cl_rate = float(args['-cl_rate'])
        self.model = SASRec_Model(self.data, self.emb_size, self.max_len, block_num, head_num, drop_rate)
        initializer = nn.init.xavier_uniform_
        self.model.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num + 2, self.emb_size)))
        self.rec_loss = torch.nn.BCEWithLogitsLoss()
        self.rec_loss_type = "bce"
        if self.config.contain("rec.loss"):
            self.rec_loss_type = str(self.config["rec.loss"]).strip().lower()
        if self.rec_loss_type not in ("bce", "bpr"):
            raise ValueError("Unsupported rec.loss: {} (expected bce or bpr)".format(self.rec_loss_type))

    def _config_on(self, key, default=False):
        if not self.config.contain(key):
            return default
        return str(self.config[key]).strip().lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _clone_state_dict_to_cpu(model):
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def train(self, target_item, stage, epochs=None, optimizer=None):
        model = self.model.cuda()
        if optimizer is None:
            optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        max_epoch = self.maxEpoch if epochs is None else epochs
        attack_recall = 0
        select_under_attack_floor = (stage == 3 and self._config_on('stage3.select_under_attack_floor', True))
        selection_history = []
        for epoch in range(max_epoch):
            model.train()
            #self.fast_evaluation(epoch)
            for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size, max_len=self.max_len)):
                seq, pos, y, neg_idx, seq_len = batch
                seq_emb = model.forward(seq, pos)
                if self.aug_type == 0: #crop
                    aug_seq1, aug_pos1, aug_len1 = SequenceAugmentor.item_crop(seq, seq_len,self.aug_rate)
                    aug_seq2, aug_pos2, aug_len2 = SequenceAugmentor.item_crop(seq, seq_len, self.aug_rate)
                    aug_emb1 = model.forward(aug_seq1, aug_pos1)
                    aug_emb2 = model.forward(aug_seq2, aug_pos2)
                    cl_emb1 = [aug_emb1[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(aug_len1)]
                    cl_emb2 = [aug_emb2[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(aug_len2)]
                elif self.aug_type == 1: #reorder
                    aug_seq1 = SequenceAugmentor.item_reorder(seq, seq_len, self.aug_rate)
                    aug_seq2 = SequenceAugmentor.item_reorder(seq, seq_len, self.aug_rate)
                    aug_emb1 = model.forward(aug_seq1, pos)
                    aug_emb2 = model.forward(aug_seq2, pos)
                    cl_emb1 = [aug_emb1[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
                    cl_emb2 = [aug_emb2[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
                else : # item mask
                    aug_seq1 = SequenceAugmentor.item_mask(seq, seq_len, self.aug_rate,self.data.item_num+1)
                    aug_seq2 = SequenceAugmentor.item_mask(seq, seq_len, self.aug_rate,self.data.item_num+1)
                    aug_emb1 = model.forward(aug_seq1, pos)
                    aug_emb2 = model.forward(aug_seq2, pos)
                    cl_emb1 = [aug_emb1[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]
                    cl_emb2 = [aug_emb2[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]
                cl_loss = self.cl_rate * InfoNCE(torch.cat(cl_emb1, 0), torch.cat(cl_emb2, 0), 1,True)
                rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
                batch_loss = rec_loss + l2_reg_loss(self.reg, model.item_emb) + cl_loss
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 50 == 0:
                    print('training:', epoch + 1, 'batch', n, 'batch_loss:', batch_loss.item(), 'rec_loss:', rec_loss.item())
            model.eval()
            if select_under_attack_floor:
                epoch_metrics = self.fast_evaluation(epoch, target_item, stage, model, return_metrics=True)
                selection_history.append((epoch_metrics, self._clone_state_dict_to_cpu(model)))
                attack_recall = epoch_metrics["attack_recall10"]
            else:
                attack_recall = self.fast_evaluation(epoch, target_item, stage, model)

        if select_under_attack_floor and selection_history:
            final_metrics = selection_history[-1][0]
            floor_attack_recall = final_metrics["attack_recall10"]
            floor_attack_ndcg = final_metrics["attack_ndcg10"]
            candidates = [
                item for item in selection_history
                if item[0]["attack_recall10"] >= floor_attack_recall and item[0]["attack_ndcg10"] >= floor_attack_ndcg
            ]
            if not candidates:
                candidates = [selection_history[-1]]
            best_metrics, best_state = max(
                candidates,
                key=lambda item: (
                    item[0]["recall10"],
                    item[0]["ndcg10"],
                    item[0]["attack_recall10"],
                    item[0]["attack_ndcg10"],
                ),
            )
            model.load_state_dict(best_state)
            if best_metrics["epoch"] != final_metrics["epoch"]:
                print(
                    "Stage-3 selection: epoch {} selected over final epoch {} "
                    "(recall10 {:.5f}->{:.5f}, ndcg10 {:.5f}->{:.5f}, "
                    "attack_recall10 {:.5f}->{:.5f}, attack_ndcg10 {:.5f}->{:.5f})".format(
                        best_metrics["epoch"],
                        final_metrics["epoch"],
                        final_metrics["recall10"],
                        best_metrics["recall10"],
                        final_metrics["ndcg10"],
                        best_metrics["ndcg10"],
                        final_metrics["attack_recall10"],
                        best_metrics["attack_recall10"],
                        final_metrics["attack_ndcg10"],
                        best_metrics["attack_ndcg10"],
                    )
                )
            attack_recall = best_metrics["attack_recall10"]
        return attack_recall

    def calculate_loss(self, seq_emb, y, neg,pos):
        y_emb = self.model.item_emb[y]
        neg_emb = self.model.item_emb[neg]
        pos_logits = (seq_emb * y_emb).sum(dim=-1)
        neg_logits = (seq_emb * neg_emb).sum(dim=-1)
        indices = np.where(pos != 0)
        if self.rec_loss_type == "bpr":
            diff = pos_logits - neg_logits
            loss = -torch.log(torch.sigmoid(diff[indices]) + 1e-8)
            return loss.mean()

        pos_labels, neg_labels = torch.ones(pos_logits.shape).cuda(), torch.zeros(neg_logits.shape).cuda()
        loss = self.rec_loss(pos_logits[indices], pos_labels[indices])
        loss += self.rec_loss(neg_logits[indices], neg_labels[indices])
        return loss

    def predict(self,seq, pos,seq_len):
        with torch.no_grad():
            seq_emb = self.model.forward(seq,pos)
            last_item_embeddings = [seq_emb[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
            score = torch.matmul(torch.cat(last_item_embeddings,0), self.model.item_emb.transpose(0, 1))
        return score.cpu().numpy(), last_item_embeddings
