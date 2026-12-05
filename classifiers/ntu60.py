"""Checkpoint loaders for the bundled NTU60 classifiers."""

import torch


def _load_weights(model, weights):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return model


def load_stgcn(weights):
    from .stgcn.st_gcn import Model

    model = Model(
        in_channels=3,
        num_class=60,
        graph_args={"layout": "ntu-rgb+d", "strategy": "spatial"},
        edge_importance_weighting=True,
    )
    return _load_weights(model, weights)


def load_agcn(weights):
    from .twosgcn.agcn import Model

    model = Model(
        num_class=60,
        num_point=25,
        num_person=2,
        graph="ntu",
        graph_args={"labeling_mode": "spatial"},
    )
    return _load_weights(model, weights)
