import importlib
import os
from concurrent.futures import Future


if os.environ.get("DRKERNEL_VLLM12_COMPAT") == "1":
    class _DeferredFuture(Future):
        def __init__(self, thunk):
            super().__init__()
            self._thunk = thunk

        def result(self, timeout=None):
            return self._thunk(timeout)

    def _patch_ray_executor(module):
        executor_cls = getattr(module, "ExternalRayDistributedExecutor", None)
        ray_mod = getattr(module, "ray", None)
        cloudpickle_mod = getattr(module, "cloudpickle", None)
        if executor_cls is None or ray_mod is None or cloudpickle_mod is None:
            return False

        def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False):
            sent_method = method if isinstance(method, str) else cloudpickle_mod.dumps(method)
            refs = [
                worker.execute_method.remote(sent_method, *args, **(kwargs or {}))
                for worker in self.workers
            ]
            if non_block:
                return _DeferredFuture(lambda wait_timeout=None: ray_mod.get(refs, timeout=wait_timeout))
            return ray_mod.get(refs, timeout=timeout)

        def execute_model(self, scheduler_output, non_block=False):
            refs = self.collective_rpc(
                "execute_model",
                args=(scheduler_output,),
                non_block=non_block,
            )
            if non_block:
                return _DeferredFuture(lambda wait_timeout=None: refs.result(timeout=wait_timeout)[0])
            return refs[0]

        def sample_tokens(self, grammar_output, non_block=False):
            refs = self.collective_rpc(
                "sample_tokens",
                args=(grammar_output,),
                non_block=non_block,
            )
            if non_block:
                return _DeferredFuture(lambda wait_timeout=None: refs.result(timeout=wait_timeout)[0])
            return refs[0]

        def take_draft_token_ids(self):
            return self.collective_rpc("take_draft_token_ids")[0]

        executor_cls.collective_rpc = collective_rpc
        executor_cls.execute_model = execute_model
        executor_cls.sample_tokens = sample_tokens
        executor_cls.take_draft_token_ids = take_draft_token_ids
        return True

    def _patch_zmq_executor(module):
        executor_cls = getattr(module, "ExternalZeroMQDistributedExecutor", None)
        pickle_mod = getattr(module, "pickle", None)
        zmq_mod = getattr(module, "zmq", None)
        if executor_cls is None or pickle_mod is None or zmq_mod is None:
            return False

        def _rpc(self, sent_method, args, kwargs):
            message = pickle_mod.dumps((sent_method, args, kwargs))
            for socket in self.sockets:
                socket.send(message, zmq_mod.DONTWAIT)
            outputs = []
            for socket in self.sockets:
                outputs.append(pickle_mod.loads(socket.recv()))
            return outputs

        def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False):
            del timeout
            sent_method = method if isinstance(method, str) else pickle_mod.dumps(method)
            call_kwargs = kwargs or {}
            if non_block:
                return _DeferredFuture(lambda _wait_timeout=None: _rpc(self, sent_method, args, call_kwargs))
            return _rpc(self, sent_method, args, call_kwargs)

        def execute_model(self, scheduler_output, non_block=False):
            outputs = self.collective_rpc(
                "execute_model",
                args=(scheduler_output,),
                non_block=non_block,
            )
            if non_block:
                return _DeferredFuture(lambda wait_timeout=None: outputs.result(timeout=wait_timeout)[0])
            return outputs[0]

        def sample_tokens(self, grammar_output, non_block=False):
            outputs = self.collective_rpc(
                "sample_tokens",
                args=(grammar_output,),
                non_block=non_block,
            )
            if non_block:
                return _DeferredFuture(lambda wait_timeout=None: outputs.result(timeout=wait_timeout)[0])
            return outputs[0]

        def take_draft_token_ids(self):
            return self.collective_rpc("take_draft_token_ids")[0]

        executor_cls.collective_rpc = collective_rpc
        executor_cls.execute_model = execute_model
        executor_cls.sample_tokens = sample_tokens
        executor_cls.take_draft_token_ids = take_draft_token_ids
        return True

    def _apply(module_name):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            return

        _patch_ray_executor(module)
        _patch_zmq_executor(module)

    # Redirect stdout→stderr during these imports so that any module-level
    # prints/INFO logs don't pollute stdout-capturing subprocesses (e.g. wandb's
    # umask probe at artifact_file_cache.py:41 runs `python -c 'print(os.umask(22))'`
    # and parses stdout as int — any extra line breaks it).
    import sys as _sys
    _saved_stdout = _sys.stdout
    _sys.stdout = _sys.stderr
    try:
        for _module_name in (
            "kernel.workers.rollout.vllm_rollout.vllm_async_engine",
            "kernel.workers.rollout.vllm_rollout.vllm_async_engine_multi_iter",
            "kernel.workers.rollout.vllm_rollout.openai_async_engine_multi_iter",
            "verl.workers.rollout.vllm_rollout.vllm_async_server",
            "verl_patch.workers.code.rollout.vllm_rollout.vllm_async_engine",
            "verl_patch.workers.code.rollout.vllm_rollout.vllm_async_server",
        ):
            _apply(_module_name)
    finally:
        _sys.stdout = _saved_stdout
