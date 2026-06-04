FROM nvidia/cuda:13.0.1-devel-ubuntu24.04
# RDMA userspace libs (libibverbs + mlx5 provider) + perftest (ib_write_bw) for raw link benchmarking
RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends \
      libibverbs1 ibverbs-providers librdmacm1 perftest && \
    rm -rf /var/lib/apt/lists/*
COPY nccl_allreduce_2node.c /work/nccl_allreduce_2node.c
RUN nvcc -O2 /work/nccl_allreduce_2node.c -lnccl -o /usr/local/bin/bench
ENTRYPOINT ["/usr/local/bin/bench"]
