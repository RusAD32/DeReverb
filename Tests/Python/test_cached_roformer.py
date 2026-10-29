"""Exact chunk-mask, cache, streaming-audio and training regressions."""
from pathlib import Path
import sys
import tempfile
import unittest
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from dereverb_roformer import BSPrototype, ModelConfig
from dereverb_roformer.cached import CachedBSPrototype, CacheLayout, CausalWOLA, initialize_cached
from dereverb_roformer.checkpoint import save_checkpoint,load_checkpoint
from dereverb_roformer.cached_training import optimize_cached_sequence,render_cached_recording


class CachedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):torch.manual_seed(13)

    def close(self,a,b,tol=3e-6):
        self.assertEqual(a.shape,b.shape)
        self.assertLessEqual(float((a.detach()-b.detach()).abs().max()),tol)

    def test_cached_matches_full_masked_sequence_and_pruned_recompute(self):
        for past in [0,3,8,11]:
            model=CachedBSPrototype(layout=CacheLayout(past,4)).eval()
            spec=torch.randn(2,32,2050)*.05
            with torch.no_grad():
                reference=model.sequence(spec);state=None;chunks=[]
                for i in range(0,32,4):
                    y,state=model(spec[:,i:i+4],state);chunks.append(y)
                self.close(torch.cat(chunks,dim=2),reference)
                length=model.recompute_past_frames+4
                shorter=model.sequence(spec[:,-length:],last_chunk_only=True)
                self.close(shorter,reference[:,:,-4:])

    def test_no_future_chunk_leakage_and_past_really_matters(self):
        model=CachedBSPrototype(layout=CacheLayout(8,4)).eval()
        spec=torch.randn(1,20,2050)*.05
        changed=spec.clone();changed[:,12:]*=10
        with torch.no_grad():
            a=model.sequence(spec);b=model.sequence(changed)
            self.close(a[:,:,:12],b[:,:,:12],0.)
            _,state=model(spec[:,:4]);y,_=model(spec[:,4:8],state)
            zero,_=model(spec[:,4:8])
            self.assertGreater(float((y-zero).abs().max()),1e-6)

    def test_lane_resets_and_isolation(self):
        model=CachedBSPrototype(layout=CacheLayout(7,4)).eval()
        spec=torch.randn(2,12,2050)*.05
        with torch.no_grad():
            _,state=model(spec[:,:4]);_,state=model(spec[:,4:8],state)
            self.assertTrue(state.valid.all())
            reset=model.reset_lanes(state,torch.tensor([False,True]))
            self.assertFalse(reset.valid[1].any())
            for k in reset.keys:self.assertEqual(float(k[32:].abs().sum()),0.)
            y,_=model(spec[:,8:],reset)
            fresh,_=model(spec[1:,8:])
            self.close(y[1:],fresh)
            alone,_=model(spec[:1,:4]);full,_=model(spec[:,:4]);self.close(alone,full[:1])

    def test_cached_and_full_sequence_gradients(self):
        model=CachedBSPrototype(layout=CacheLayout(7,4))
        original=torch.randn(1,12,2050)*.05;grads=[];inputs=[]
        for cached in [False,True]:
            model.zero_grad(set_to_none=True);spec=original.clone().requires_grad_()
            if cached:
                state=None;ys=[]
                for i in range(0,12,4):
                    y,state=model(spec[:,i:i+4],state);ys.append(y)
                y=torch.cat(ys,dim=2)
            else:y=model.sequence(spec)
            y.square().mean().backward()
            grads.append({n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None})
            inputs.append(spec.grad.clone())
        self.assertEqual(grads[0].keys(),grads[1].keys())
        for n in grads[0]:self.close(grads[0][n],grads[1][n],2e-5)
        self.close(*inputs,2e-5)

    def test_detach_truncates_past_gradients(self):
        model=CachedBSPrototype(layout=CacheLayout(7,4))
        earlier=torch.randn(1,4,2050,requires_grad=True)
        _,state=model(earlier)
        y,_=model(torch.randn(1,4,2050),state.detach())
        y.square().mean().backward()
        self.assertIsNone(earlier.grad)

    def test_causal_wola_identity_and_chunk_boundaries(self):
        for chunk in [1,4,24]:
            layout=CacheLayout(8,chunk);front=CausalWOLA(layout)
            wave=torch.randn(2,layout.output_samples*5)*.05
            padded=torch.nn.functional.pad(wave,(0,layout.output_samples*((1536+layout.output_samples-1)//layout.output_samples)))
            state=front.initial_state(2);ys=[]
            for raw in padded.split(layout.output_samples,dim=-1):
                spec,analysis=front.analyze(raw,state)
                enhanced=spec.reshape(2,chunk,1025,2).permute(0,2,1,3)
                y,state=front.synthesize(enhanced,analysis,state);ys.append(y)
            recovered=torch.cat(ys,dim=-1)[:,1536:1536+wave.shape[-1]]
            self.close(recovered,wave,1e-7)

    def test_audio_stream_matches_full_sequence_training_path(self):
        layout=CacheLayout(7,4);model=CachedBSPrototype(layout=layout);front=CausalWOLA(layout)
        wave=torch.randn(1,layout.output_samples*4)*.05
        audio=front.initial_state(1);cache=None;specs=[];ys=[]
        with torch.no_grad():
            for raw in wave.split(layout.output_samples,dim=-1):
                spec,analysis=front.analyze(raw,audio);specs.append(spec)
                enhanced,cache=model(spec,cache)
                y,audio=front.synthesize(enhanced,analysis,audio);ys.append(y)
            ref=model.sequence(torch.cat(specs,dim=1));state=front.initial_state(1);refs=[]
            for i,raw in enumerate(wave.split(layout.output_samples,dim=-1)):
                _,analysis=front.analyze(raw,state)
                y,state=front.synthesize(ref[:,:,i*4:i*4+4],analysis,state);refs.append(y)
            self.close(torch.cat(ys,dim=-1),torch.cat(refs,dim=-1),2e-6)

    def test_weights_transfer_checkpoint_and_optimizer_resume(self):
        model=CachedBSPrototype(layout=CacheLayout(7,4));regular=BSPrototype()
        initialize_cached(model,regular)
        self.assertEqual(sum(p.numel() for p in model.parameters()),1129958)
        for a,b in zip(model.backbone.parameters(),regular.backbone.parameters()):self.close(a,b,0.)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        spec=torch.randn(1,12,2050)*.05
        for _ in range(2):
            opt.zero_grad();model.sequence(spec).square().mean().backward();opt.step()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cached.pt';save_checkpoint(path,model,optimizer=opt,step=2)
            restored=CachedBSPrototype(layout=model.layout);other=torch.optim.AdamW(restored.parameters())
            load_checkpoint(path,restored,optimizer=other)
            for m,o in [(model,opt),(restored,other)]:
                o.zero_grad();m.sequence(spec).square().mean().backward();o.step()
            for a,b in zip(model.parameters(),restored.parameters()):self.close(a,b,0.)
            with self.assertRaises(ValueError):load_checkpoint(path,regular)
            with self.assertRaises(ValueError):load_checkpoint(path,CachedBSPrototype(layout=CacheLayout(8,4)))

    def test_waveform_training_alignment_and_real_right_context(self):
        layout=CacheLayout(7,4);model=CachedBSPrototype(layout=layout)
        wave=torch.randn(2,6*layout.output_samples)*.05
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        calls=[];seen=[]
        def loss(pred,target):
            seen.append(target.detach().clone())
            return torch.nn.functional.l1_loss(pred,target)
        result=optimize_cached_sequence(model,wave,wave,optimizer,loss,warmup_blocks=1,
            supervised_blocks=4,tbptt_blocks=2,gradient_accumulation=2,on_optimizer_step=lambda:calls.append(1))
        self.assertEqual(result['supervised_samples'],2*4*layout.output_samples)
        self.close(torch.cat(seen,dim=-1),wave[:,layout.output_samples:5*layout.output_samples],0.)
        self.assertEqual(result['optimizer_updates'],2)
        self.assertEqual(len(calls),2)
        self.assertTrue(all(not t.requires_grad for t in result['final_cache'].keys))
        with self.assertRaises(ValueError):
            optimize_cached_sequence(model,wave[:,:-1],wave[:,:-1],optimizer,loss,
                                     warmup_blocks=1,supervised_blocks=4)
        rendered,_=render_cached_recording(model,wave[:1,:7003])
        self.assertEqual(rendered.shape,(1,7003));self.assertTrue(torch.isfinite(rendered).all())

    def test_fresh_start_training_and_frontend_lane_reset(self):
        layout=CacheLayout(7,4);model=CachedBSPrototype(layout=layout)
        wave=torch.randn(1,2*layout.output_samples)*.05
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        result=optimize_cached_sequence(model,wave,wave,optimizer,torch.nn.functional.l1_loss,
                                       warmup_blocks=0,supervised_blocks=1,tbptt_blocks=2)
        self.assertEqual(result['supervised_samples'],layout.output_samples)
        front=CausalWOLA(layout);state=front.initial_state(2)
        spec,analysis=front.analyze(torch.randn(2,layout.output_samples),state)
        enhanced=spec.reshape(2,4,1025,2).permute(0,2,1,3)
        _,state=front.synthesize(enhanced,analysis,state)
        reset=front.reset_lanes(state,torch.tensor([False,True]));fresh=front.initial_state(1)
        for a,b in zip(reset,fresh):self.close(a[1:],b,0.)


if __name__=='__main__':unittest.main()
