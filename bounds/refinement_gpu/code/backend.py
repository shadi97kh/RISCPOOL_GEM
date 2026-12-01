"""Batched float64 CUDA kernels for box bounds and compatible scale intervals.

`Backend` compiles the CUDA source `kernels.cu`, which must sit next to this
file, with NVRTC when it is created, and launches its two kernels on arrays
packed on the CPU:

    responses(boxes)  lower and upper response bound of each requested target
                      on each box (source box times scale interval), with the
                      extremizing point of each bound
    calibrate(boxes)  the scale interval of each box that is compatible with
                      the calibration interval, or "empty"

The CPU side only validates, packs and unpacks. A kernel that cannot bracket a
root or fails its residual check returns "fallback" for that box.

Environment, to be set before this module is imported:

    CUDA_VISIBLE_DEVICES   exactly one device
    ONEPOOL_NVRTC_LIBRARY  path of the NVRTC shared library (libnvrtc.so.*)
"""
import ctypes as C, os, time
from pathlib import Path
import numpy as np
import torch
DEVICE=os.environ.get('CUDA_VISIBLE_DEVICES','')
assert DEVICE and ',' not in DEVICE,'set CUDA_VISIBLE_DEVICES to exactly one device'
assert torch.cuda.is_available() and torch.cuda.device_count()==1
P=Path(__file__).resolve().parent
class Backend:
 def __init__(self):
  self.kernel_s=0.;self.transfer_s=0.;self.calls=0;self.queries=0
  torch.cuda.init();torch.empty(1,device='cuda:0',dtype=torch.float64)
  self.nv=C.CDLL(os.environ['ONEPOOL_NVRTC_LIBRARY']);self.cu=C.CDLL('libcuda.so.1')
  def check(code):
   if code:raise RuntimeError(f'CUDA/NVRTC status {code}')
  self.check=check;prog=C.c_void_p();code=(P/'kernels.cu').read_bytes();check(self.nv.nvrtcCreateProgram(C.byref(prog),code,b'kernels.cu',0,None,None))
  opts=[b'--gpu-architecture=compute_75',b'--std=c++14',b'--fmad=false'];arr=(C.c_char_p*len(opts))(*opts);rc=self.nv.nvrtcCompileProgram(prog,len(opts),arr)
  sz=C.c_size_t();self.nv.nvrtcGetProgramLogSize(prog,C.byref(sz));log=C.create_string_buffer(sz.value);self.nv.nvrtcGetProgramLog(prog,log)
  if rc:raise RuntimeError(log.value.decode())
  check(self.nv.nvrtcGetPTXSize(prog,C.byref(sz)));ptx=C.create_string_buffer(sz.value);check(self.nv.nvrtcGetPTX(prog,ptx));self.nv.nvrtcDestroyProgram(C.byref(prog));self.module=C.c_void_p();check(self.cu.cuModuleLoadData(C.byref(self.module),ptx));self.funcs={}
  for name in ['responses','calibrate']:
   f=C.c_void_p();check(self.cu.cuModuleGetFunction(C.byref(f),self.module,name.encode()));self.funcs[name]=f
 def launch(self,name,arr,shape,ints,threads):
  start=time.perf_counter();x=torch.as_tensor(np.ascontiguousarray(arr),dtype=torch.float64,device='cuda:0');y=torch.empty(shape,dtype=torch.float64,device='cuda:0');torch.cuda.synchronize();self.transfer_s+=time.perf_counter()-start
  a=C.c_void_p(x.data_ptr());b=C.c_void_p(y.data_ptr());vs=[a,b]+[C.c_int(v) for v in ints];args=(C.c_void_p*len(vs))(*[C.cast(C.byref(v),C.c_void_p) for v in vs]);e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
  stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
  self.check(self.cu.cuLaunchKernel(self.funcs[name],(threads+63)//64,1,1,64,1,1,0,stream,args,None));e1.record();e1.synchronize();self.kernel_s+=e0.elapsed_time(e1)/1000
  start=time.perf_counter();out=y.cpu().numpy();torch.cuda.synchronize();self.transfer_s+=time.perf_counter()-start;self.calls+=1;self.queries+=threads;return out
 def responses(self,boxes):
  if not boxes:return []
  n=len(boxes[0]['l']);k=len(boxes[0]['targets']);assert 0<n<=64
  for b in boxes:
   self.validate(b);assert len(b['l'])==n and len(b['targets'])==k
  arr=np.array([b['l']+b['u']+b['x']+b['xp']+b['a']+b['targets'] for b in boxes],float)
  out=self.launch('responses',arr,(len(boxes),k,2,n+6),[len(boxes),n,k],len(boxes)*k*2);results=[]
  for b,oo in zip(boxes,out):
   if np.any(oo[:,:,5]!=0):results.append({'status':'fallback','reason':'GPU root bracket/residual check failed'});continue
   rows=[];ds=[]
   for t,v in zip(b['targets'],oo):
    if not np.all(np.isfinite(v)) or v[0,0]>v[1,0]:raise RuntimeError('invalid GPU response')
    rows.append(dict(target_index=t,lower=float(v[0,0]),upper=float(v[1,0])))
    ds.append(dict(target_index=t,lower_witness=dict(q=v[0,6:].tolist(),a=float(v[0,1])),upper_witness=dict(q=v[1,6:].tolist(),a=float(v[1,1])),diagnostics=[dict(bracket=z[2:4].tolist(),scaled_residual=float(z[4])) for z in v]))
   results.append(dict(status='interval',targets=rows,diagnostics=dict(targets=ds),formal_outward_certificate=False))
  return results
 def calibrate(self,boxes):
  if not boxes:return []
  n=len(boxes[0]['l'])
  for b in boxes:
   self.validate(dict(b,xp=b['xcal'],targets=[b['cal_target']]))
   if np.any(np.array(b['xcal'])<b['x']) or not 0<b['ci'][0]<=b['ci'][1]<1:raise ValueError('invalid calibration design/interval')
  arr=np.array([b['l']+b['u']+b['x']+b['xcal']+b['a']+[b['cal_target']]+b['ci'] for b in boxes],float)
  out=self.launch('calibrate',arr,(len(boxes),3),[len(boxes),n],len(boxes));return [dict(status=['interval','empty','fallback'][int(v[2])],lower=float(v[0]),upper=float(v[1])) for v in out]
 @staticmethod
 def validate(b):
  l,u,x,p=map(np.asarray,[b['l'],b['u'],b['x'],b['xp']]);a=b['a'];ts=b['targets']
  if not(l.ndim==u.ndim==x.ndim==p.ndim==1 and l.shape==u.shape==x.shape==p.shape) or not np.all(np.isfinite(np.concatenate([l,u,x,p,a]))) or np.any(l<=0) or np.any(u>=1) or np.any(l>u) or np.any(x<0) or np.any(p<0) or not 0<a[0]<=a[1] or not ts or len(set(ts))!=len(ts) or any(not isinstance(t,(int,np.integer)) or t<0 or t>=len(l) for t in ts):raise ValueError('invalid rectangular input')
