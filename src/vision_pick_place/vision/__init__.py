# torch-dependent modules (model, train, LearnedEstimator) are imported lazily
# by their users; importing vision_pick_place.vision must stay cheap for sim-only code paths.
