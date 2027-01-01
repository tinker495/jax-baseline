import os
import pickle
import tempfile

import jax
import numpy as np


class FileCheckpointStore:
    def save(self, path, state):
        os.makedirs(path, exist_ok=True)
        host_state = jax.device_get(state)
        structure = jax.tree_util.tree_map(lambda _leaf: 0, host_state)
        arrays_tmp = None
        tree_tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path, prefix=".arrays.npy.", suffix=".tmp", delete=False
            ) as handle:
                arrays_tmp = handle.name
                for leaf in jax.tree_util.tree_leaves(host_state):
                    np.save(handle, leaf, allow_pickle=False)

            with tempfile.NamedTemporaryFile(
                dir=path, prefix=".tree.pkl.", suffix=".tmp", delete=False
            ) as handle:
                tree_tmp = handle.name
                pickle.dump(structure, handle)

            os.replace(arrays_tmp, os.path.join(path, "arrays.npy"))
            arrays_tmp = None
            os.replace(tree_tmp, os.path.join(path, "tree.pkl"))
            tree_tmp = None
        finally:
            for tmp in (arrays_tmp, tree_tmp):
                if tmp is not None:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass

    def restore(self, path):
        with open(os.path.join(path, "tree.pkl"), "rb") as handle:
            structure = pickle.load(handle)

        leaves, treedef = jax.tree.flatten(structure)
        with open(os.path.join(path, "arrays.npy"), "rb") as handle:
            values = [np.load(handle) for _ in leaves]
        return jax.tree.unflatten(treedef, values)
