// 2-node NCCL all-reduce bandwidth sweep.
// rank 0 = TCP server (publishes ncclUniqueId), rank 1 = client.
// Usage: bench <rank:0|1> <rank0_ip> [max_bytes]
#include <nccl.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#define PORT 29501
#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA err %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(2);} }while(0)
#define NK(x) do{ ncclResult_t r=(x); if(r!=ncclSuccess){fprintf(stderr,"NCCL err %s:%d: %s\n",__FILE__,__LINE__,ncclGetErrorString(r));exit(3);} }while(0)

static int send_all(int fd,const char*p,size_t n){while(n){ssize_t w=write(fd,p,n);if(w<=0)return -1;n-=w;p+=w;}return 0;}
static int recv_all(int fd,char*p,size_t n){while(n){ssize_t r=read(fd,p,n);if(r<=0)return -1;n-=r;p+=r;}return 0;}
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec/1e9;}

int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: %s <rank 0|1> <rank0_ip> [max_bytes]\n",argv[0]);return 1;}
  int rank=atoi(argv[1]); const char*ip=argv[2];
  size_t maxb=(argc>3)?strtoull(argv[3],0,10):(size_t)1<<30; // default 1 GiB
  int nranks=2;

  ncclUniqueId id;
  if(rank==0){
    NK(ncclGetUniqueId(&id));
    int s=socket(AF_INET,SOCK_STREAM,0); int opt=1; setsockopt(s,SOL_SOCKET,SO_REUSEADDR,&opt,sizeof(opt));
    struct sockaddr_in a; memset(&a,0,sizeof(a)); a.sin_family=AF_INET; a.sin_addr.s_addr=INADDR_ANY; a.sin_port=htons(PORT);
    if(bind(s,(struct sockaddr*)&a,sizeof(a))<0){perror("bind");return 1;}
    listen(s,1); fprintf(stderr,"[rank0] listening :%d\n",PORT);
    int c=accept(s,0,0); if(c<0){perror("accept");return 1;}
    if(send_all(c,(char*)&id,sizeof(id))<0){perror("send");return 1;} close(c); close(s);
  } else {
    int s=socket(AF_INET,SOCK_STREAM,0); struct sockaddr_in a; memset(&a,0,sizeof(a));
    a.sin_family=AF_INET; a.sin_port=htons(PORT); inet_pton(AF_INET,ip,&a.sin_addr);
    int t=0; while(connect(s,(struct sockaddr*)&a,sizeof(a))<0){if(++t>200){perror("connect");return 1;}usleep(100000);}
    if(recv_all(s,(char*)&id,sizeof(id))<0){perror("recv");return 1;} close(s);
  }

  CK(cudaSetDevice(0));
  ncclComm_t comm; NK(ncclCommInitRank(&comm,nranks,id,rank));
  size_t maxcount=maxb/sizeof(float);
  float *sbuf,*rbuf; CK(cudaMalloc(&sbuf,maxcount*sizeof(float))); CK(cudaMalloc(&rbuf,maxcount*sizeof(float)));
  CK(cudaMemset(sbuf,1,maxcount*sizeof(float)));
  cudaStream_t st; CK(cudaStreamCreate(&st));

  if(rank==0){
    printf("\n==== 2-node NCCL all-reduce bandwidth sweep ====\n");
    printf("%12s %12s %12s %12s\n","size(MB)","time(ms)","algbw(GB/s)","busbw(GB/s)");
  }
  for(size_t bytes=(size_t)1<<20; bytes<=maxb; bytes<<=1){
    size_t count=bytes/sizeof(float);
    for(int i=0;i<5;i++) NK(ncclAllReduce(sbuf,rbuf,count,ncclFloat,ncclSum,comm,st));
    CK(cudaStreamSynchronize(st));
    int iters=(bytes<(size_t)(64<<20))?50:20;
    double t0=now();
    for(int i=0;i<iters;i++) NK(ncclAllReduce(sbuf,rbuf,count,ncclFloat,ncclSum,comm,st));
    CK(cudaStreamSynchronize(st));
    double per=(now()-t0)/iters;
    double algbw=(double)bytes/per, busbw=algbw*2.0*(nranks-1)/nranks;
    if(rank==0) printf("%12.1f %12.3f %12.2f %12.2f\n", bytes/1e6, per*1e3, algbw/1e9, busbw/1e9);
  }
  ncclCommDestroy(comm); CK(cudaFree(sbuf)); CK(cudaFree(rbuf));
  return 0;
}
