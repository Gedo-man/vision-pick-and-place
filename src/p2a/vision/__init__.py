# torch-dependent modules (model, train, LearnedEstimator) are imported lazily
# by their users; importing p2a.vision must stay cheap for sim-only code paths.
