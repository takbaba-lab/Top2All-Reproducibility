"""Controlled source adapter for four condition-aware V4 reviewer comparisons."""
import sys
from pathlib import Path

group, raw_path, *args = sys.argv[1:]
assert group in {"G1-random","G1-dropout","G1-tune","G2-last-best"}
path=Path(raw_path)
assert path.name=="train_log1p_oof_clean24410.py"
source=path.read_text()

def edit(old,new):
    global source
    if source.count(old)!=1:raise RuntimeError(f"Unexpected canonical code anchor: {old[:64]}")
    source=source.replace(old,new,1)

helpers="""
def encoder_digest(encoder, selected_only=False):
    import hashlib
    h = hashlib.sha256()
    for name, value in encoder.named_parameters():
        if selected_only and not value.requires_grad:
            continue
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
"""
edit("\ndef main():\n","\n"+helpers+"\ndef main():\n")
enc="    for p in encoder.parameters():\n        p.requires_grad = False\n"
base=enc+"""    pretrained_initial_sha = encoder_digest(encoder)
    encoder_seed = None
"""
if group=="G1-random":
    base+="""    encoder_seed = 20261204 + args.seed
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(encoder_seed)
        encoder.apply(encoder._init_weights)
    assert pretrained_initial_sha != encoder_digest(encoder)
"""
if group=="G1-tune":
    base+="""    selected_encoder = encoder.encoder.layer[-1]
    for p in selected_encoder.parameters():
        p.requires_grad = True
"""
edit(enc,base)
init="""    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
"""
prefix="""    encoder_initial_sha = encoder_digest(encoder)
    selected_initial_sha = encoder_digest(encoder, selected_only=True)
    encoder_param_ids = {id(p) for p in encoder.parameters()}
    encoder_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    head_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in encoder_param_ids)
"""
if group=="G1-tune":
    edit("        with torch.no_grad():\n            outputs = self.encoder",
         "        with torch.set_grad_enabled(self.training):\n            outputs = self.encoder")
    edit(init,prefix+"""    assert encoder_trainable > 0
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in model.parameters() if p.requires_grad and id(p) not in encoder_param_ids], lr=float(args.lr)),
        dict(params=[p for p in encoder.parameters() if p.requires_grad], lr=1e-5),
    ], weight_decay=float(args.weight_decay))
""")
else:
    edit(init,prefix+"    assert encoder_trainable == 0\n"+init)
if group=="G1-dropout":
    edit("    if train:\n        model.train()\n    else:\n        model.eval()\n",
         """    if train:
        model.train()
        model.encoder.eval()
        assert model.mlp.training and not model.encoder.training
        assert all(not x.training for x in model.encoder.modules())
        assert all(x.training for x in model.mlp.modules() if isinstance(x, nn.Dropout))
    else:
        model.eval()
""")
if group=="G2-last-best":
    edit("    # ---- update run_meta with dataset info ----",
         """    outer_train = train_meta.copy()
    inner_fit_rep, inner_val_rep = sorted(int(r) for r in outer_train['rep'].unique())
    train_meta = outer_train[outer_train['rep'] == inner_fit_rep].copy()
    val_meta = outer_train[outer_train['rep'] == inner_val_rep].copy()
    assert len(train_meta) == len(val_meta) == len(test_meta) == 8
    partitions = [set(x.sample_id) for x in (train_meta,val_meta,test_meta)]
    assert not partitions[0] & partitions[1] and not partitions[0] & partitions[2] and not partitions[1] & partitions[2]
    run_meta['inner_fit_rep'] = inner_fit_rep
    run_meta['inner_val_rep'] = inner_val_rep
    run_meta['inner_val_sample_ids'] = val_meta.sample_id.tolist()

    # ---- update run_meta with dataset info ----""")
    edit('    print("[INFO] train_loader batches:", len(train_loader))',
         """    val_dataset = ZFBulkDatasetV5(
        meta_df=val_meta, topn_dir=args.topn_dir, full_dir=args.full_dir,
        common_genes=common_genes, cell_type_to_id=cell_type_to_id, topn_field=topn_field,
        symbol2ensembl=symbol2ensembl, ensembl2id=ensembl2id, pad_id=pad_id,
        max_seq_len=args.max_seq_len,
    )
    # A dedicated loader RNG prevents validation iteration from consuming the fitting RNG.
    val_rng = torch.Generator().manual_seed(args.seed + 700000)
    val_loader = DataLoader(val_dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=0,
                            generator=val_rng, collate_fn=lambda b: collate_fn_v5(b, pad_id=pad_id))
    history = []
    best = float("inf")
    best_state = None
    best_epoch = 0
    print("[INFO] train_loader batches:", len(train_loader))""")
    edit("        last_train_loss, last_train_mse, last_train_zero = train_loss, train_mse, train_zero\n",
         """        val_loss, val_mse, val_zero = run_epoch(model, val_loader, compute_loss_v5, optimizer, device, train=False)
        assert np.isfinite(val_loss)
        history.append(dict(epoch=epoch,training_loss=train_loss,training_mse=train_mse,training_bce=train_zero,
                            validation_loss=val_loss,validation_mse=val_mse,validation_bce=val_zero))
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key,value in model.state_dict().items()}
        last_train_loss, last_train_mse, last_train_zero = train_loss, train_mse, train_zero
""")
    edit("    torch.save(ckpt_obj, last_ckpt_path)\n",
         """    ckpt_obj.update(inner_fit_rep=inner_fit_rep,inner_val_rep=inner_val_rep,training_loss_history=history,
                    selected_epoch=int(args.epochs),validation_epoch_loss=history[-1]['validation_loss'])
    torch.save(ckpt_obj, last_ckpt_path)
    assert best_state is not None and best_epoch > 0
    chosen = dict(ckpt_obj,model_state_dict=best_state,checkpoint_selection="best_inner_validation",
                  selected_epoch=best_epoch,validation_epoch_loss=best,
                  epochs_completed=best_epoch,final_train_loss=history[best_epoch-1]['training_loss'],
                  final_train_mse=history[best_epoch-1]['training_mse'],final_train_zero_loss=history[best_epoch-1]['training_bce'])
    torch.save(chosen,last_ckpt_path.replace("_last.pt","_best_inner.pt"))
    with open(os.path.join(args.out_ckpt_dir, "inner_trajectory.json"), "x") as fp:
        json.dump(dict(best_epoch=best_epoch,last_epoch=int(args.epochs),history=history,
            train_sample_ids=train_meta.sample_id.tolist(),validation_sample_ids=val_meta.sample_id.tolist(),
            test_sample_ids=test_meta.sample_id.tolist()),fp,indent=2,allow_nan=False)
""")
else:
    pass
telemetry="""
    encoder_final_sha = encoder_digest(encoder)
    selected_final_sha = encoder_digest(encoder, selected_only=True)
    if encoder_trainable:
        assert selected_final_sha != selected_initial_sha
    else:
        assert encoder_initial_sha == encoder_final_sha
    with open(os.path.join(args.out_ckpt_dir, "encoder_telemetry.json"), "x") as fp:
        json.dump(dict(encoder_random_seed=encoder_seed,encoder_trainable=encoder_trainable,head_trainable=head_trainable,
            encoder_initial_sha256=encoder_initial_sha,encoder_final_sha256=encoder_final_sha,
            pretrained_initial_sha256=pretrained_initial_sha,encoder_lr=(1e-5 if encoder_trainable else None),
            encoder_training=(not _REV03_DROPOUT_DISABLED)),fp,indent=2)
"""
edit('    print("[DONE] Training finished.")',telemetry+'    print("[DONE] Training finished.")')
# Compile against the original path so its canonical relative imports resolve normally.
sys.argv=[str(path),*args]
scope={"__name__":"__main__","__file__":str(path),"_REV03_DROPOUT_DISABLED":group=="G1-dropout"}
exec(compile(source,str(path),"exec"),scope)
