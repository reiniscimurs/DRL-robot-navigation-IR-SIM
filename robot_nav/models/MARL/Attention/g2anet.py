"""G2ANet comparison: relaxed gates applied after all-peer normalization.

Uses the same local trajectory features and geometric edge features as IGA.
The continuous Gumbel gates learn through the action gradient; no REINFORCE
term is used for this baseline. Evaluation uses deterministic binary gates.
"""
from torch import nn

from robot_nav.models.MARL.Attention.iga import Attention, GoalAttentionLayer


class G2ANet(Attention):
    relaxed_selection = True

    def __init__(self, embedding_dim, local_state_dim=5):
        super().__init__(embedding_dim, local_state_dim)
        self.message_graph = GoalAttentionLayer(embedding_dim, 10, embedding_dim,
                                                score_mode="dot")
        del self.decode_1, self.decode_2
        self.decoding = nn.Linear(2 * embedding_dim, 2 * embedding_dim)

    def decode(self, features):
        return self.decoding(features)
