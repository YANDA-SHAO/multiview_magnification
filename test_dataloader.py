from torch.utils.data import DataLoader
from datasets.multiview_dataset import MultiViewVibrationDataset

root = r"C:\Users\285261K\kubric_run\output_train100"

ds = MultiViewVibrationDataset(
    root=root,
    normalize_mode="-11",
    require_seg=False,
    expected_num_views=2,
)

print("dataset size:", len(ds))

sample = ds[0]
for k, v in sample.items():
    if hasattr(v, "shape"):
        print(k, v.shape)
    else:
        print(k, type(v), v)

loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0)
batch = next(iter(loader))

print("batch A0:", batch["A0"].shape)
print("batch B0:", batch["B0"].shape)
print("batch Y0:", batch["Y0"].shape)
print("batch A1:", batch["A1"].shape)
print("batch K0:", batch["K0"].shape)
print("batch T_w2c0:", batch["T_w2c0"].shape)