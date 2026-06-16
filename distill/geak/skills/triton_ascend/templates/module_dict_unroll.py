# ModuleDict unroll guidance:
# Do not iterate `for module in self.module_dict.values(): x = module(x)`.
# Read known entries by key, for example `self.module_dict["conv1"].weight`, and call Triton wrappers.
# For conv/relu/conv/relu, call conv2d wrapper twice and fuse ReLU in each conv epilogue.
