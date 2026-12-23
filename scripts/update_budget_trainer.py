"""Isolated trainer copy for the batch-update experiment; original resume code remains unchanged."""
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scripts.run_validated_search_50 import make_network
from scripts.compare_training_50 import metrics,predict,save_json
from scripts.train_author_recipe_50 import atomic_checkpoint

def train_chunk(folder, X, y, offset, roles, recipe, seed, epochs, device, chunk, batch_size=256):
    """Return only completed tuning metrics; never reads test responses during fitting."""
    done = folder/'done.json'
    if done.is_file():
        record=json.loads(done.read_text())
        for name,expected in record['sha256'].items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Completed fit changed: '+str(folder/name))
        return record['tuning_metrics']
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    if device=='cuda':torch.cuda.manual_seed_all(seed)
    model=make_network(X.shape[1],recipe).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3,min_lr=1e-5)
    generator=torch.Generator().manual_seed(seed)
    epoch,stale,best,history,best_state=0,0,float('inf'),[],None
    checkpoint=folder/'last_epoch.pt'
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        epoch,stale,best,history,best_state=state['epoch'],state['stale'],state['best'],state['history'],state['best_state']
        generator.set_state(state['generator'].cpu());torch.set_rng_state(state['rng'].cpu())
        if device=='cuda':torch.cuda.set_rng_state(state['cuda_rng'].cpu())
    target=y-offset
    fit=roles['fit'];tune=roles['tune']
    tx=torch.tensor(X[fit],device=device);ty=torch.tensor(target[fit,None],device=device)
    new=0
    while epoch<epochs and stale<12:
        started=time.monotonic();model.train()
        order=torch.randperm(len(fit),generator=generator).to(device)
        for start in range(0,len(fit),batch_size):
            indices=order[start:start+batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred=model(tx[indices]);actual=ty[indices]
            if recipe['loss']=='mae':loss=torch.nn.functional.l1_loss(pred,actual)
            else:
                loss=torch.nn.functional.mse_loss(pred,actual)
                if recipe['loss']=='rmse':loss=torch.sqrt(loss+1e-6)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss.')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
        tuning=metrics(y[tune],predict(model,X[tune],device)+offset[tune])
        score=tuning['rmse'];epoch+=1
        if not np.isfinite(score):raise ValueError('Nonfinite validation score.')
        if score<best-1e-6:best=float(score);stale=0;best_state=copy.deepcopy(model.state_dict())
        else:stale+=1
        scheduler.step(score)
        history.append(dict(epoch=epoch,tuning_rmse=float(score),learning_rate=optimizer.param_groups[0]['lr'],batch_size=batch_size,completed_optimizer_steps=epoch*int(np.ceil(len(fit)/batch_size)),seconds=time.monotonic()-started))
        atomic_checkpoint(checkpoint,dict(epoch=epoch,stale=stale,best=best,history=history,best_state=best_state,
                          model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                          generator=generator.get_state(),rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else torch.empty(0,dtype=torch.uint8)))
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        print(f'{folder.name} epoch {epoch}/{epochs} tuning RMSE={score:.6f}, best={best:.6f}',flush=True)
        new+=1
        if chunk and new>=chunk and epoch<epochs and stale<12:return None
    model.load_state_dict(best_state)
    tuning=metrics(y[tune],predict(model,X[tune],device)+offset[tune])
    torch.save({k:v.detach().cpu() for k,v in best_state.items()},folder/'best_model.pt')
    save_json(done,dict(tuning_metrics=tuning,completed_epochs=epoch,
                       best_epoch=int(min(history,key=lambda row:row['tuning_rmse'])['epoch']),
                       sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ['best_model.pt','history.csv']}))
    return tuning
