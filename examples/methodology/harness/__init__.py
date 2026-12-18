"""
The shared harness of the methodology track: data paths, dataset loaders, the three input shapes, tasks,
metrics, configuration and one training loop for every PyTorch model.

Every method in ``examples/methodology`` reads its data through this package, so that the input each method
receives is explicit and every comparison runs on the same subjects, landmarks and targets.

Scripts in ``examples/methodology/`` import it as ``harness``: Python puts a script's own folder on the import
path, so ``python examples/methodology/<script>.py`` finds it without installation.
"""
