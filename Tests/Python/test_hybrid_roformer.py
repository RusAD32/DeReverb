"""Semantic/state/training regression checks for the RoFormer research prototype."""
import copy
from pathlib import Path
import sys
import tempfile
import types
import unittest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from dereverb_roformer import BSPrototype, ModelConfig, ChunkLayout, ChunkFrontend
from dereverb_roformer.checkpoint import save_checkpoint, load_checkpoint, initialize_hybrid
from dereverb_roformer.training import optimize_sequence, render_recording


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)
        self.layout=ChunkLayout(8,4,4)
        self.front=ChunkFrontend()
        self.spec=torch.randn(2,self.layout.frames,2050)*.05

    def assertClose(self,a,b,tol=3e-6):
        self.assertEqual(a.shape,b.shape)
        self.assertLessEqual(float((a-b).abs().max()),tol)

    def test_private_import_preserves_trainer_namespace(self):
        sentinel=types.ModuleType('models')
        old=sys.modules.get('models')
        sys.modules['models']=sentinel
        try:
            BSPrototype()
            self.assertIs(sys.modules['models'],sentinel)
        finally:
            if old is None:sys.modules.pop('models',None)
            else:sys.modules['models']=old

    def test_regular_matches_original_backbone_spectral_mapping(self):
        from unittest.mock import patch
        model=BSPrototype().eval()
        b,t,_=self.spec.shape
        original_spec=torch.view_as_complex(self.spec.reshape(b,t,1025,2).permute(0,2,1,3).contiguous())
        captured={}
        def capture_inverse(value,*args,**kwargs):
            captured['enhanced']=value.clone()
            return torch.zeros(b,4096)
        with torch.no_grad(), patch('torch.stft',return_value=original_spec), patch('torch.istft',side_effect=capture_inverse):
            model.backbone(torch.zeros(b,4096))
        with torch.no_grad():actual,_=model.prediction(self.spec,None,self.layout,prune=False)
        self.assertClose(actual,torch.view_as_real(captured['enhanced']),1e-7)

    def test_sizes_and_zero_gate_checkpoint_transfer(self):
        regular=BSPrototype().eval();hybrid=BSPrototype(hybrid=True).eval()
        self.assertEqual(sum(p.numel() for p in regular.parameters()),1129958)
        self.assertEqual(sum(p.numel() for p in hybrid.parameters()),1221224)
        initialize_hybrid(hybrid,regular)
        state=torch.randn(2,32,64)
        with torch.no_grad():
            expected,_=regular(self.spec,None,self.layout)
            actual,new_state=hybrid(self.spec,state,self.layout)
        self.assertClose(actual,expected,1e-7)
        self.assertEqual(new_state.shape,(2,32,64))
        self.assertEqual(new_state.dtype,torch.float32)

    def test_stage_memory_features_update_and_pruning(self):
        model=BSPrototype(hybrid=True,stage_memory=True).eval()
        state=model.initial_state(2).normal_()
        self.assertEqual(state.shape,(2,2,32,64))
        self.assertEqual(state[:1].numel()*state.element_size(),16384)
        for reader in model.memory_reads:reader.gate.data.fill_(.3)
        captured=[]
        handles=[]
        for temporal,_ in model.backbone.layers:
            handles.append(temporal.register_forward_pre_hook(
                lambda module,args: captured.append(args[0].detach().clone())))
        with torch.no_grad():
            full,features=model.prediction(self.spec,state,self.layout,prune=False)
            for handle in handles:handle.remove()
            small,pruned_features=model.prediction(self.spec,state,self.layout,prune=True)
            self.assertClose(features,pruned_features,1e-7)
            self.assertClose(self.front.synthesize(full,self.layout,False),self.front.synthesize(small,self.layout))
            self.assertEqual(features.shape,(2,2,4,32,64))
            for i in range(2):
                expected=captured[i].reshape(2,32,self.layout.frames,64).permute(0,2,1,3)
                self.assertClose(features[:,i],expected[:,8:12],1e-7)
            self.assertGreater(float((features[:,0]-features[:,1]).abs().max()),1e-4)
            next_state=model.advance_memory(features,state)
            for i,memory in enumerate(model.stage_memories):
                # Explicitly update only the four new centers, once.
                inputs=features[:,i].permute(0,2,1,3).reshape(64,4,64).contiguous()
                _,hidden=memory(inputs,state[:,i].reshape(1,64,64).contiguous())
                self.assertClose(next_state[:,i],hidden.reshape(2,32,64),1e-7)
            _,warm=model(self.spec,state,self.layout)
            self.assertClose(model.warmup_chunk(self.spec,state,self.layout),warm,1e-7)
            alone,alone_state=model(self.spec[:1],state[:1],self.layout)
            both,both_state=model(self.spec,state,self.layout)
            self.assertClose(alone,both[:1]);self.assertClose(alone_state,both_state[:1])
            reset=model.reset_lanes(state,torch.tensor([False,True]))
            self.assertClose(reset[:1],state[:1],0.)
            self.assertEqual(float(reset[1].abs().sum()),0.)

    def test_stage_memory_transfer_training_and_checkpoint(self):
        regular=BSPrototype().eval()
        model=BSPrototype(hybrid=True,stage_memory=True)
        initialize_hybrid(model,regular)
        with torch.no_grad():
            expected,_=regular(self.spec,None,self.layout)
            actual,_=model(self.spec,model.initial_state(2).normal_(),self.layout)
            self.assertClose(actual,expected,1e-7)
        for reader in model.memory_reads:reader.gate.data.fill_(.3)
        past=self.spec.clone().requires_grad_()
        _,state=model(past,None,self.layout)
        later,_=model(torch.randn_like(past),state,self.layout)
        later.square().mean().backward()
        self.assertGreater(float(past.grad.abs().sum()),0.)
        for memory in model.stage_memories:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in memory.parameters() if p.grad is not None),0.)
        wave=torch.randn(1,5*self.layout.output_samples+self.layout.lookahead_frames*512)*.05
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        result=optimize_sequence(model,wave,wave,self.layout,optimizer,torch.nn.functional.l1_loss,
                                 warmup_blocks=1,supervised_blocks=4,tbptt_blocks=2)
        self.assertEqual(result['optimizer_updates'],2)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'stage.pt'
            save_checkpoint(path,model,optimizer=optimizer)
            restored=BSPrototype(hybrid=True,stage_memory=True)
            load_checkpoint(path,restored,optimizer=torch.optim.AdamW(restored.parameters()))
            with torch.no_grad():
                a,h=model(self.spec,None,self.layout);b,j=restored(self.spec,None,self.layout)
                self.assertClose(a,b,0.);self.assertClose(h,j,0.)
            with self.assertRaises(ValueError):load_checkpoint(path,BSPrototype(hybrid=True))
            with self.assertRaises(ValueError):load_checkpoint(path,regular)

    def test_stage_memory_reads_and_gradient_pruning(self):
        model=BSPrototype(hybrid=True,stage_memory=True)
        for reader in model.memory_reads:reader.gate.data.fill_(.3)
        state=model.initial_state(2).normal_()
        gradients=[]
        for prune in [False,True]:
            model.zero_grad(set_to_none=True)
            enhanced,next_state=model(self.spec,state,self.layout,prune=prune)
            wave=self.front.synthesize(enhanced,self.layout,prune)
            (wave.square().mean()+.01*next_state.square().mean()).backward()
            gradients.append({name:p.grad.detach().clone() for name,p in model.named_parameters() if p.grad is not None})
        self.assertEqual(gradients[0].keys(),gradients[1].keys())
        for name in gradients[0]:self.assertClose(gradients[0][name],gradients[1][name],2e-5)
        with torch.no_grad():
            base,features=model.prediction(self.spec,state,self.layout)
            for stage in range(2):
                changed=state.clone();changed[:,stage].normal_()
                y,other=model.prediction(self.spec,changed,self.layout)
                self.assertGreater(float((y-base).abs().max()),1e-6)
                self.assertClose(features[:,0],other[:,0],0.)
                if stage==1:self.assertClose(features,other,0.)
                else:self.assertGreater(float((features[:,1]-other[:,1]).abs().max()),1e-6)

    def test_pruning_matches_full_for_regular_and_live_memory(self):
        for hybrid_mode in [False,True]:
            model=BSPrototype(hybrid=hybrid_mode).eval()
            if hybrid_mode:
                for read in model.memory_reads:read.gate.data.fill_(.4)
            state=model.initial_state(2)
            if state is not None:state.normal_()
            with torch.no_grad():
                full,h1=model(self.spec,state,self.layout,prune=False)
                small,h2=model(self.spec,state,self.layout,prune=True)
                self.assertClose(self.front.synthesize(full,self.layout,False),self.front.synthesize(small,self.layout))
                if hybrid_mode:self.assertClose(h1,h2,1e-7)

    def test_global_stft_agrees_with_raw_stream_windows(self):
        wave=torch.randn(2,20000)*.05
        layout=ChunkLayout(8,4,4)
        spectrum=self.front.analyze_recording(wave,layout)
        for start in [0,4,12,32,36]:
            window=self.front.raw_window(wave,start,layout)
            actual=self.front.analyze_window(window,layout)
            expected=self.front.spectral_window(spectrum,start,layout)
            self.assertClose(actual,expected,2e-5)

    def test_stream_identity_including_first_and_last_samples(self):
        wave=torch.randn(2,15013)*.05
        for layout in [ChunkLayout(0,4,4),ChunkLayout(8,4,4),ChunkLayout(12,4,4)]:
            spectrum=self.front.analyze_recording(wave,layout)
            chunks=[]
            for start in range(0,(wave.shape[-1]+511)//512,layout.output_frames):
                spec=self.front.spectral_window(spectrum,start,layout)
                enhanced=spec[:,layout.first_needed:layout.last_needed].reshape(2,-1,1025,2).permute(0,2,1,3).contiguous()
                chunks.append(self.front.synthesize(enhanced,layout))
            actual=torch.cat(chunks,dim=-1)[:,:wave.shape[-1]]
            self.assertClose(actual,wave,2e-7)

    def test_memory_commits_new_frames_once_and_ignores_explicit_future(self):
        model=BSPrototype(hybrid=True).eval()
        short,long=ChunkLayout(4,4,4),ChunkLayout(12,4,4)
        spectrum=torch.randn(2,60,2050)*.05
        states=[]
        with torch.no_grad():
            for layout in [short,long]:
                h=model.initial_state(2)
                committed=[]
                for start in [0,4,8,12]:
                    window=self.front.spectral_window(spectrum,start,layout)
                    _,emb=model.prediction(window,h,layout)
                    committed.append(emb)
                    _,h=model(window,h,layout)
                initial=model.initial_state(2)
                together=model.advance_memory(torch.cat(committed,dim=1),initial)
                self.assertClose(h,together,1e-6)
                states.append(h)
            self.assertClose(*states,1e-6)
            h=model.initial_state(2)
            window=self.front.spectral_window(spectrum,12,long)
            changed=window.clone();changed[:,long.past_frames+long.output_frames:]*=10
            _,a=model(window,h,long);_,b=model(changed,h,long)
            self.assertClose(a,b,1e-7)

    def test_memory_is_used_and_lanes_are_independent(self):
        model=BSPrototype(hybrid=True).eval()
        for read in model.memory_reads:read.gate.data.fill_(.5)
        a=torch.randn(2,32,64);b=a.clone();b[1].normal_()
        with torch.no_grad():
            y1,h1=model(self.spec,a,self.layout);y2,h2=model(self.spec,b,self.layout)
            self.assertClose(y1[0],y2[0],1e-7)
            self.assertGreater(float((y1[1]-y2[1]).abs().max()),1e-6)
            alone,ha=model(self.spec[:1],a[:1],self.layout)
            self.assertClose(alone,y1[:1]);self.assertClose(ha,h1[:1])
            reset=torch.tensor([False,True])
            y,_=model(self.spec,a,self.layout,reset_mask=reset)
            zero=a.clone();zero[1].zero_()
            ref,_=model(self.spec,zero,self.layout)
            self.assertClose(y,ref,1e-7)

    def test_backpropagation_through_memory_and_detach_boundary(self):
        model=BSPrototype(hybrid=True)
        for read in model.memory_reads:read.gate.data.fill_(.3)
        past=self.spec.clone().requires_grad_()
        _,state=model(past,None,self.layout)
        later=torch.randn_like(self.spec)
        prediction,_=model(later,state,self.layout)
        prediction.square().mean().backward()
        self.assertGreater(float(past.grad.abs().sum()),0.)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.memory.parameters()))
        model.zero_grad(set_to_none=True);past=self.spec.clone().requires_grad_()
        _,state=model(past,None,self.layout)
        prediction,_=model(later,state.detach(),self.layout)
        prediction.square().mean().backward()
        self.assertIsNone(past.grad)

    def test_initial_retention_biases_cover_slow_timescales(self):
        model=BSPrototype(hybrid=True)
        h=model.config.memory_dim
        z=(model.memory.bias_ih_l0[h:2*h]+model.memory.bias_hh_l0[h:2*h]).sigmoid()
        self.assertGreater(float(z.min().detach()),.95)
        self.assertGreater(float(z.max().detach()),.997)
        self.assertLess(float(z.max().detach()),1.)

    def test_zero_gate_has_learning_signal(self):
        model=BSPrototype(hybrid=True)
        state=torch.randn(2,32,64)
        y,_=model(self.spec,state,self.layout)
        y.square().mean().backward()
        self.assertTrue(any(read.gate.grad is not None and read.gate.grad.abs()>0 for read in model.memory_reads))

    def test_checkpoint_resume_and_contract_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'regular.pt';regular=BSPrototype();opt=torch.optim.AdamW(regular.parameters())
            save_checkpoint(path,regular,optimizer=opt,step=12,extra={'framing':self.layout.contract()})
            restored=BSPrototype();ropt=torch.optim.AdamW(restored.parameters())
            result=load_checkpoint(path,restored,optimizer=ropt)
            self.assertEqual(result['step'],12)
            hybrid=BSPrototype(hybrid=True);initialize_hybrid(hybrid,path)
            with self.assertRaises(ValueError):load_checkpoint(path,hybrid)
            with self.assertRaises(ValueError):initialize_hybrid(BSPrototype(ModelConfig(dim=32),hybrid=True),path)

    def test_real_lookahead_not_scored_and_update_callback(self):
        model=BSPrototype(hybrid=True)
        layout=self.layout
        samples=5*layout.output_samples+layout.lookahead_frames*512
        wave=torch.randn(1,samples)*.05
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        callbacks=[]
        result=optimize_sequence(model,wave,wave,layout,optimizer,torch.nn.functional.l1_loss,
            warmup_blocks=1,supervised_blocks=4,tbptt_blocks=2,on_optimizer_step=lambda:callbacks.append(1))
        self.assertEqual(result['optimizer_updates'],2)
        self.assertEqual(len(callbacks),2)
        self.assertEqual(result['supervised_samples'],4*layout.output_samples)
        with self.assertRaises(ValueError):
            optimize_sequence(model,wave[:,:-1],wave[:,:-1],layout,optimizer,torch.nn.functional.l1_loss,
                warmup_blocks=1,supervised_blocks=4)

    def test_accumulation_and_auxiliary_checkpoint_state(self):
        model=BSPrototype(hybrid=True)
        layout=self.layout
        samples=5*layout.output_samples+layout.lookahead_frames*512
        wave=torch.randn(1,samples)*.05
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,1,gamma=.5)
        result=optimize_sequence(model,wave,wave,layout,optimizer,torch.nn.functional.l1_loss,
            warmup_blocks=1,supervised_blocks=4,tbptt_blocks=1,gradient_accumulation=2,
            on_optimizer_step=scheduler.step)
        self.assertEqual(result['optimizer_updates'],2)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'],2.5e-5)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'hybrid.pt'
            save_checkpoint(path,model,optimizer=optimizer,components={'scheduler':scheduler})
            restored=BSPrototype(hybrid=True)
            ropt=torch.optim.AdamW(restored.parameters(),lr=1e-4)
            rsched=torch.optim.lr_scheduler.StepLR(ropt,1,gamma=.5)
            load_checkpoint(path,restored,optimizer=ropt,components={'scheduler':rsched})
            self.assertEqual(scheduler.state_dict(),rsched.state_dict())
            self.assertEqual(ropt.param_groups[0]['lr'],optimizer.param_groups[0]['lr'])

    def test_strict_raw_lookahead_boundary(self):
        layout=self.layout
        wave=torch.randn(1,24000)*.05
        changed=wave.clone()
        start=12
        horizon=(start+layout.output_frames+layout.lookahead_frames)*512
        changed[:,horizon:]*=100
        a=self.front.spectral_window(self.front.analyze_recording(wave,layout),start,layout)
        b=self.front.spectral_window(self.front.analyze_recording(changed,layout),start,layout)
        self.assertClose(a,b,1e-7)

    def test_checkpoint_continues_the_same_optimizer_update(self):
        model=BSPrototype(hybrid=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        wave=torch.randn(1,4*self.layout.output_samples+self.layout.lookahead_frames*512)*.05
        kwargs=dict(warmup_blocks=1,supervised_blocks=3,tbptt_blocks=3)
        optimize_sequence(model,wave,wave,self.layout,optimizer,torch.nn.functional.l1_loss,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'hybrid.pt';save_checkpoint(path,model,optimizer=optimizer,step=1)
            restored=BSPrototype(hybrid=True);other=torch.optim.AdamW(restored.parameters(),lr=1e-4)
            load_checkpoint(path,restored,optimizer=other)
            optimize_sequence(model,wave,wave,self.layout,optimizer,torch.nn.functional.l1_loss,**kwargs)
            optimize_sequence(restored,wave,wave,self.layout,other,torch.nn.functional.l1_loss,**kwargs)
            for a,b in zip(model.parameters(),restored.parameters()):self.assertClose(a,b,1e-7)

    def test_pruned_gradients_match_full_emitted_region(self):
        model=BSPrototype(hybrid=True)
        for reader in model.memory_reads:reader.gate.data.fill_(.3)
        state=torch.randn(2,32,64)
        gradients=[]
        for prune in [False,True]:
            model.zero_grad(set_to_none=True)
            enhanced,next_state=model(self.spec,state,self.layout,prune=prune)
            wave=self.front.synthesize(enhanced,self.layout,prune)
            (wave.square().mean()+.01*next_state.square().mean()).backward()
            gradients.append({name:p.grad.detach().clone() for name,p in model.named_parameters() if p.grad is not None})
        self.assertEqual(gradients[0].keys(),gradients[1].keys())
        for name in gradients[0]:self.assertClose(gradients[0][name],gradients[1][name],2e-5)

    def test_sequence_training_smoke(self):
        wave=torch.randn(2,15000)*.05
        for hybrid in [False,True]:
            model=BSPrototype(hybrid=hybrid)
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
            parameter=next(p for p in model.backbone.parameters() if p.requires_grad)
            before=parameter.detach().clone()
            result=optimize_sequence(model,wave,wave,self.layout,optimizer,torch.nn.functional.l1_loss,
                                     warmup_blocks=1,tbptt_blocks=2,max_grad_norm=5)
            self.assertEqual(result['optimizer_updates'],4)
            self.assertEqual(result['supervised_samples'],2*(15000-self.layout.output_samples))
            self.assertGreater(float((parameter.detach()-before).abs().max()),0.)
            if hybrid:self.assertFalse(result['final_state'].requires_grad)
            output,state=render_recording(model,wave[:1],self.layout)
            self.assertEqual(output.shape,wave[:1].shape)
            self.assertTrue(torch.isfinite(output).all())


if __name__=='__main__':unittest.main()
