"""Names of the environment backends, shared by the builder and the command line.

Free of imports, so that reading the names loads no simulator.
"""

HOST_BACKENDS = ("gymnasium", "envpool")
# These step all their environments in one batch of torch tensors on the GPU, with continuous
# actions only.
TORCH_BACKENDS = ("mjlab", "isaaclab")
ENV_BACKENDS = HOST_BACKENDS + TORCH_BACKENDS
