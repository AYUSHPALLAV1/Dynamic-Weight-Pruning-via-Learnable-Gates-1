"""Measure hard masking with a dense gate-folding control."""
from io import BytesIO
from statistics import median
from time import perf_counter
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from solution import PrunableLinear


@torch.no_grad()
def report(name, layer, x, y):
    buf = BytesIO()
    torch.save(layer.state_dict(), buf)
    pred = layer(x).argmax(1)
    times = []
    for _ in range(31):
        start = perf_counter()
        layer(x)
        times.append((perf_counter() - start) * 1e6)
    print(name, "accuracy", (pred == y).float().mean().item(),
          "zeros", int((layer.weight == 0).sum()), "bytes", buf.tell(),
          "median batch us", round(median(times), 2))


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x, y = load_digits(return_X_y=True)
    train, test, labels, target = train_test_split(
        torch.tensor(x / 16, dtype=torch.float32), torch.tensor(y, dtype=torch.long),
        test_size=0.2, stratify=y, random_state=42)
    layer = PrunableLinear(64, 10)
    opt = torch.optim.Adam(layer.parameters(), lr=0.04)
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(layer(train), labels)
        (loss + 0.001 * layer.sparsity_loss()).backward()
        opt.step()
    with torch.no_grad():
        gates = layer.get_gates()
        plain = torch.nn.Linear(64, 10)
        plain.weight.copy_(layer.weight * gates)
        plain.bias.copy_(layer.bias)
        torch.testing.assert_close(plain(test), layer(test))
        report("gated", layer, test, target)
        report("folded", plain, test, target)
        plain.weight.masked_fill_(gates < gates.median(), 0)
        assert int((plain.weight == 0).sum()) >= 319
        report("masked", plain, test, target)


if __name__ == "__main__":
    main()
