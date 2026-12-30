"""Shared runner. Keep this stable until the individual checks pass."""
import argparse
import csv
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from dataset import split, Sketches, eager
from models import build, step
from metrics import confusion, recalls
from prepare import LABELS


def reference_step(model, x, y, loss_fn, optimizer):
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.inference_mode()
def evaluate(model, loader, loss_fn):
    model.eval()
    total = 0.
    actual, predicted = [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * len(y)
        actual.extend(y.tolist())
        predicted.extend(logits.argmax(dim=1).tolist())
    accuracy = sum(a == b for a, b in zip(actual, predicted)) / len(actual)
    return total / len(actual), accuracy, actual, predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', choices=['practice', 'team'])
    parser.add_argument('model', choices=['linear', 'cnn'])
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--custom', action='store_true')
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--test', action='store_true', help='Score an existing checkpoint only')
    args = parser.parse_args()
    if args.epochs < 1 or (args.augment and not args.custom):
        parser.error('Use positive epochs. Augmentation requires --custom.')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    train, val, test = split(Path('data') / args.data)
    print('train / val / test', len(train), len(val), len(test))
    tag = f'{args.data}-{args.model}-{args.seed}'
    if args.custom:
        tag += '-custom'
    if args.augment:
        tag += '-aug'
    out = Path('runs') / tag
    out.mkdir(parents=True, exist_ok=True)
    file = out / 'best.pt'
    print(out)
    model = build(args.model)
    loss_fn = nn.CrossEntropyLoss()

    def loader(rows, training=False):
        ds = Sketches(rows, training and args.augment) if args.custom else eager(rows)
        gen = torch.Generator().manual_seed(args.seed)
        return DataLoader(ds, batch_size=16, shuffle=training, generator=gen)

    if not args.test:
        opt = torch.optim.Adam(model.parameters(), lr=.003)
        update = reference_step if args.model == 'linear' else step
        best = -1
        train_batches, val_batches = loader(train, True), loader(val)
        with (out / 'history.csv').open('w', newline='') as f:
            log = csv.writer(f)
            log.writerow(['epoch', 'train_loss', 'val_loss', 'val_accuracy'])
            for epoch in range(1, args.epochs+1):
                model.train()
                total = 0.
                for x, y in train_batches:
                    total += update(model, x, y, loss_fn, opt) * len(y)
                loss, acc, _, _ = evaluate(model, val_batches, loss_fn)
                log.writerow([epoch, total/len(train), loss, acc])
                print(f'{epoch:02} train {total/len(train):.3f} val {loss:.3f} acc {acc:.1%}')
                if acc > best:
                    best = acc
                    torch.save(dict(model=args.model, state=model.state_dict(),
                                    epoch=epoch, labels=LABELS, config=vars(args)), file)
    ck = torch.load(file, map_location='cpu', weights_only=True)
    model.load_state_dict(ck['state'])
    group, rows = ('test', test) if args.test else ('val', val)
    _, acc, actual, predicted = evaluate(model, loader(rows), loss_fn)
    print(f"epoch {ck['epoch']} | {group} {acc:.2%}")
    with (out / (group+'.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'truth', 'guess'])
        for (path, _), a, b in zip(rows, actual, predicted):
            writer.writerow([str(path), LABELS[a], LABELS[b]])
    if args.report:
        matrix = confusion(actual, predicted)
        print('true / predicted', *LABELS)
        for label, row, recall in zip(LABELS, matrix, recalls(matrix)):
            print(label, row, 'recall', recall)


if __name__ == '__main__':
    main()
