"""Selected shared-backbone model with identical per-task candidate initialization."""

from typing import List

import torch
import torch.nn as nn

from model.downstream_model import DownstreamMultiTaskModel, MultiClassifierOutput


class DownstreamMultiTaskModelNCMTL(DownstreamMultiTaskModel):
    """Baseline downstream network with one clusterable layer per task."""

    SUPPORTED_TASKS = {"ks", "si", "er", "ic"}

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        task_type = kwargs.get("task_type")
        if task_type is None and len(args) >= 2:
            task_type = args[1]
        tasks = task_type.split("_") if isinstance(task_type, str) else []
        if not tasks or len(tasks) != len(set(tasks)) or not set(tasks) <= self.SUPPORTED_TASKS:
            raise ValueError(
                "NCMTL task_type must contain unique tasks from ks, si, er, ic"
            )
        super().__init__(*args, **kwargs)

        self.shared_activation = nn.Identity()

        embedding_dim_shared2 = int(self.hidden_layer.out_features)
        output_dims = self._output_dims_from_task_type(task_type)
        self.candidate_dim = embedding_dim_shared2
        self.candidate_layers = nn.ModuleList(
            nn.Linear(embedding_dim_shared2, embedding_dim_shared2, bias=False)
            for _ in output_dims
        )
        self.identical_candidate_initialization = True
        with torch.no_grad():
            initial_weight = self.candidate_layers[0].weight.detach().clone()
            for candidate_layer in self.candidate_layers[1:]:
                candidate_layer.weight.copy_(initial_weight)
        self.classifiers = nn.ModuleList(
            nn.Linear(embedding_dim_shared2, output_dim) for output_dim in output_dims
        )

    def _shared_embedding(self, input_seq: torch.Tensor, apply_dropout: bool) -> torch.Tensor:
        embedding = self.projector_layer(input_seq)
        embedding = self.shared_activation(embedding)
        embedding = self.pooling.get_vector_after_pooling(embedding, dim=1)
        if apply_dropout:
            embedding = self.dropout_shared1(embedding)
        embedding = self.hidden_layer(embedding)
        embedding = self.shared_activation(embedding)
        if apply_dropout:
            embedding = self.dropout_shared2(embedding)
        return embedding

    def forward(self, input_seq):
        shared_embedding = self._shared_embedding(input_seq, apply_dropout=True)
        logits_list = []
        prediction_list = []
        for candidate, classifier in zip(self.candidate_layers, self.classifiers):
            logits = classifier(candidate(shared_embedding))
            logits_list.append(logits)
            prediction_list.append(torch.argmax(logits, dim=1))
        return MultiClassifierOutput(
            logits=tuple(logits_list), prediction=tuple(prediction_list)
        )

    def get_all_embeddings(self, input_seq):
        """Return the shared FC2 representation, before NCMTL candidates."""
        return self._shared_embedding(input_seq, apply_dropout=False)

    def get_candidate_weight_tensors(self) -> List[torch.Tensor]:
        return [layer.weight for layer in self.candidate_layers]
