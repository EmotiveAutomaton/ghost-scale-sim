"""Observation encoder. A finite receiver has no continuous side channel."""
import numpy as np
from .common import softmax


def dims(arm, d=5):
    bits, kind, k = arm
    w = d if bits==0 else bits
    enc = (d+1)*bits
    if kind == "lookup":
        return enc+(2**bits)*2*d
    if kind in ("joint","hard","top2","cone"):
        return enc+(w+1)*k+k*2*d+(w+1 if kind=="cone" else 0)
    if kind in ("dense","heads"):
        return enc+(w+1)*k+k*(d if kind=="heads" else 2*d)+2*d
    if kind == "teacher":
        return enc+2*d
    return enc+(w+1)*k+k*2*d+2*d


def send(obs,w,bits):
    if bits == 0:
        return obs
    e = w[:,:bits*(obs.shape[-1]+1)].reshape(len(w),-1,bits)
    return (obs@e[:,:-1]+e[:,None,-1,:]>=0).astype(float)*2-1


def receive(message,w,arm,d=5,disable=None):
    bits,kind,k = arm
    w = w[:,(d+1)*bits:]
    p = len(w)
    if kind == "lookup":
        ids = ((message>0)@(2**np.arange(bits))).astype(int)
        raw = w.reshape(p,-1,d*2)[np.arange(p)[:,None],ids]
        mix = None
    elif kind == "teacher":
        raw = message[:,:,:1]*w[:,None,:]
        mix = None
    else:
        off = (message.shape[-1]+1)*k
        weights = w[:,:off].reshape(p,-1,k)
        hidden = message@weights[:,:-1]+weights[:,None,-1,:]
        rest = w[:,off:]
        mix = None
        if kind in ("joint","hard","top2","cone"):
            table = rest[:,:2*d*k].reshape(p,k,2*d)
            if kind=="hard":
                mix = np.eye(k)[hidden.argmax(-1)]
            elif kind=="top2":
                ix = np.partition(hidden,-2,axis=-1)[:,:,-2,None]
                mix = softmax(np.where(hidden<ix,-1e8,hidden))
            else:
                mix = softmax(hidden)
            if disable is not None:
                mix = mix.copy()
                mix[:,:,disable] = 0.
                mix /= np.maximum(mix.sum(-1,keepdims=True),1e-12)
            if kind=="cone":
                table = table/np.maximum(np.linalg.norm(table,axis=-1,keepdims=True),1e-12)
                amp = rest[:,2*d*k:]
                scale = 1+np.tanh(message@amp[:,:-1,None]+amp[:,None,-1:])
                raw = (mix@table)*scale
            else:
                raw = mix@table
        elif kind=="heads":
            heads = np.tanh(hidden).reshape(p,-1,2,k//2).transpose(0,2,1,3)
            coeff = rest[:,:k*d].reshape(p,2,k//2,d)
            raw = (heads@coeff).transpose(0,2,1,3).reshape(p,-1,d*2)+rest[:,None,k*d:]
        else:
            h = np.tanh(hidden) if kind=="dense" else hidden
            raw = h@rest[:,:k*2*d].reshape(p,k,d*2)+rest[:,None,k*2*d:]
    # The receiver sees symbols and its own weights only.
    return .85*np.tanh(raw[:,:,:d]), .5+.5*np.tanh(raw[:,:,d:]),mix


def entropy(ids):
    unique,counts = np.unique(ids,return_counts=True)
    p = counts/counts.sum()
    return float(-(p*np.log2(p)).sum()),len(unique)
