"""Batched trilinear MRC renderer shared by the 10-core CPU and OpenCL arms."""
from pathlib import Path
from time import perf_counter as now
import os
import mrcfile
import numpy as np
from solver import v3

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
__kernel void align(__global const float *q, __global float *out,
                    __constant const double *m, int n, int first) {
    int i = get_global_id(0), x=i%n, y=(i/n)%n, z=i/(n*n)+first;
    double p[3];
    for(int a=0;a<3;a++){
        p[a]=m[4*a+3]+m[4*a]*z+m[4*a+1]*y+m[4*a+2]*x;
        if(p[a]<0.0 || p[a]>n-1) {out[i]=0;return;}
    }
    int k=(int)p[0],j=(int)p[1],h=(int)p[2];
    double value=0;
    for(int dz=0;dz<2;dz++) for(int dy=0;dy<2;dy++) for(int dx=0;dx<2;dx++) {
        double w=(dz?p[0]-k:1.0-(p[0]-k))*(dy?p[1]-j:1.0-(p[1]-j))*(dx?p[2]-h:1.0-(p[2]-h));
        value += w*q[(min(k+dz,n-1)*n+min(j+dy,n-1))*n+min(h+dx,n-1)];
    }
    out[i]=(float)value;
}
"""
class GPU:
    def __init__(self, source, batch):
        t=now()
        import pyopencl as cl
        self.cl=cl
        device=next((d for p in cl.get_platforms() for d in p.get_devices()
                     if d.type & cl.device_type.GPU and 'NVIDIA' in d.vendor), None)
        if device is None:
            raise RuntimeError('GPU rendering requires an NVIDIA OpenCL device; select cpu for CPU rendering.')
        if source.size > np.iinfo(np.int32).max:
            raise ValueError('GPU rendering requires the source voxel count to fit a signed 32-bit index.')
        if 'cl_khr_fp64' not in device.extensions.split():
            raise ValueError(f'{device.name} lacks double precision (cl_khr_fp64).')
        slab_bytes = batch * source.shape[1] * source.shape[2] * source.itemsize
        params_bytes = 12 * np.dtype(np.float64).itemsize
        buffers = (source.nbytes, slab_bytes, params_bytes)
        if sum(buffers) > device.global_mem_size:
            raise ValueError(f'{device.name} has {device.global_mem_size} bytes of memory; '
                             f'rendering requires at least {sum(buffers)} bytes.')
        self.name=device.name
        self.ctx=cl.Context([device])
        self.queue=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.program=cl.Program(self.ctx,KERNEL).build()
        self.kernel=self.program.align
        flags=cl.mem_flags
        try:
            self.source = cl.Buffer(self.ctx, flags.READ_ONLY, source.nbytes)
            self.target = cl.Buffer(self.ctx, flags.WRITE_ONLY, slab_bytes)
            self.params = cl.Buffer(self.ctx, flags.READ_ONLY, params_bytes)
            self.init_s = now() - t
            t = now()
            ev = cl.enqueue_copy(self.queue, self.source, source, is_blocking=True)
        except cl.Error as exc:
            raise RuntimeError(f'{device.name} failed to allocate or upload rendering buffers: {exc}. '
                               f'Largest buffer {max(buffers)} bytes, reported single allocation limit '
                               f'{device.max_mem_alloc_size} bytes.') from exc
        self.upload_s=now()-t
        self.upload_device_s=self.duration(ev)
    @staticmethod
    def duration(event): return (event.profile.end-event.profile.start)*1e-9
    def render(self, mat, off, n, z, buf):
        cl=self.cl
        packed=np.ascontiguousarray(np.column_stack([mat,off]),dtype=np.float64)
        cl.enqueue_copy(self.queue,self.params,packed,is_blocking=True)
        event=self.kernel(self.queue,(buf.size,),None,self.source,self.target,self.params,np.int32(n),np.int32(z))
        copy=cl.enqueue_copy(self.queue,buf,self.target,is_blocking=True)
        return self.duration(event),self.duration(copy)

def geometry(case,pose):
    ref, query = case.native_grid('ref'), case.native_grid('query')
    mat, off = v3.render_geometry(query, ref, pose)
    return ref[0].T, query[0].T, ref[1], ref[2], mat, off

def render(case,pose,path,pool,gpu):
    r,q,ro,rs,mat,off=geometry(case,pose)
    n=r.shape[0];batch=min(40,n)
    assert r.shape==q.shape==(n,n,n) and q.flags.c_contiguous
    stage=dict(compute_s=0.,readback_device_s=0.,kernel_device_s=0.,write_stats_sync_s=0.)
    t=now()
    low,high=float('inf'),-float('inf');total=sq=0.
    buf=np.empty((batch,n,n),np.float32) if gpu else None
    with mrcfile.new_mmap(path,shape=r.shape,mrc_mode=2,overwrite=False) as dest:
        dest.voxel_size=tuple(rs);dest.header.origin=tuple(ro)
        for z in range(0,n,batch):
            end=min(n,z+batch);s=now()
            if gpu:
                block=buf[:end-z]
                k,c=gpu.render(mat,off,n,z,block)
                stage['kernel_device_s']+=k;stage['readback_device_s']+=c
                blocks=[block]
            else:
                blocks=list(v3.render_tiles(q, r.shape, mat, off, z, end, pool))
            stage['compute_s']+=now()-s
            s=now();i=z
            for block in blocks:
                dest.data[i:i+len(block)]=block;i+=len(block)
                low=min(low,float(block.min()));high=max(high,float(block.max()))
                total+=block.sum(dtype=float);sq+=np.einsum('ijk,ijk->',block,block,dtype=float)
            stage['write_stats_sync_s']+=now()-s
        s=now()
        dest.header.dmin=low;dest.header.dmax=high;dest.header.dmean=total/r.size
        dest.header.rms=np.sqrt(max(0,sq/r.size-(total/r.size)**2));dest.flush()
    with Path(path).open('rb') as f:os.fsync(f.fileno())
    stage['write_stats_sync_s']+=now()-s
    stage['wall_s']=now()-t
    return stage
