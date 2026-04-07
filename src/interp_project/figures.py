from dataclasses import dataclass, field
from typing import List, Iterable
from collections import Counter
from itertools import groupby
import numpy as np
import matplotlib.pyplot as plt
from datasets import Dataset

@dataclass
class ObjectCounts():
    true: int = 0
    counterfactual: int = 0

    @property
    def total(self) -> int: return self.true + self.counterfactual

@dataclass
class RowObjectCounts():
    unmodified: ObjectCounts = field(default_factory=ObjectCounts)
    rome: ObjectCounts = field(default_factory=ObjectCounts)

def get_count_matrices(runs_counts: List[List[RowObjectCounts]], totals: List[int]) -> plt.Figure:
    """
    Produces a figure with four matrices, one for each split.
    Each matrix shows the RowObjectCounts with average counts and 90% ranges,
    normalized by the total number of entries for that split.
    
    Args:
        runs_counts: List of 4 lists, each containing 20 RowObjectCounts objects
        totals: List of 4 integers, the total count for each split
    """
    splits = ['English Present', 'English Absent', 'Spanish Present', 'Spanish Absent']
    langs = ['en', 'en', 'es', 'es']
    presences = ['present', 'absent', 'present', 'absent']

    # Create figure with GridSpec to make room for colorbars
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.05], hspace=0.3, wspace=0.3)
    
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1])
    ]
    cbar_ax_en = fig.add_subplot(gs[0, 2])
    cbar_ax_es = fig.add_subplot(gs[1, 2])

    # Compute max average for color scale
    all_averages = []
    for i in range(4):
        runs = runs_counts[i]
        total = totals[i]
        averages = [
            np.mean([r.unmodified.true for r in runs]) / total,
            np.mean([r.unmodified.counterfactual for r in runs]) / total,
            np.mean([r.rome.true for r in runs]) / total,
            np.mean([r.rome.counterfactual for r in runs]) / total
        ]
        all_averages.extend(averages)
    vmax = max(all_averages)

    im_en = None
    im_es = None
    
    for i in range(4):
        ax = axes[i]
        runs = runs_counts[i]
        total = totals[i]

        # Compute averages and 90% ranges (drop highest and lowest values from 20 runs)
        def get_range(values):
            sorted_vals = sorted(values)
            return [sorted_vals[1], sorted_vals[-2]]
        
        avg_data = np.array([
            [np.mean([r.unmodified.true for r in runs]) / total, np.mean([r.unmodified.counterfactual for r in runs]) / total],
            [np.mean([r.rome.true for r in runs]) / total, np.mean([r.rome.counterfactual for r in runs]) / total]
        ])

        range_data = np.array([
            [
                [get_range([r.unmodified.true for r in runs])[j] / total for j in range(2)],
                [get_range([r.unmodified.counterfactual for r in runs])[j] / total for j in range(2)]
            ],
            [
                [get_range([r.rome.true for r in runs])[j] / total for j in range(2)],
                [get_range([r.rome.counterfactual for r in runs])[j] / total for j in range(2)]
            ]
        ])

        cmap = 'Blues' if langs[i] == 'en' else 'Oranges'
        hatch = '.' if presences[i] == 'absent' else ''

        im = ax.imshow(avg_data, cmap=cmap, vmin=0, vmax=vmax)
        
        # Store image for colorbars
        if langs[i] == 'en':
            im_en = im
        else:
            im_es = im

        # Add hatching for absent (transparent)
        if hatch:
            for ii in range(2):
                for jj in range(2):
                    rect = plt.Rectangle((jj - 0.5, ii - 0.5), 1, 1, fill=False, hatch=hatch, edgecolor='black', linewidth=0, alpha=0.2)
                    ax.add_patch(rect)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['True', 'Counterfactual'])
        ax.set_yticklabels(['Unmodified', 'ROME'])
        ax.set_title(splits[i])

        # Add text annotations
        for ii in range(2):
            for jj in range(2):
                main_text = f"{avg_data[ii, jj]*100:.3f}%"
                sub_text = f"[{range_data[ii, jj, 0]*100:.3f}%-{range_data[ii, jj, 1]*100:.3f}%]"
                ax.text(jj, ii - 0.2, main_text, ha="center", va="center", color="black", fontsize=12)
                ax.text(jj, ii + 0.2, sub_text, ha="center", va="center", color="black", fontsize=8)

    # Add separate colorbars for English and Spanish
    fig.colorbar(im_en, cax=cbar_ax_en, label='English')
    fig.colorbar(im_es, cax=cbar_ax_es, label='Spanish')
    
    return fig

def get_num_implications_distribution(examples: Iterable[dict], cf_length: int) -> Counter:
    """
    Compute the distribution of number of implications per CounterFact row.
    """
    groups = groupby(examples, lambda example: example['original_relation'].format(example['original_subject']))
    num_implications = [len(list(group)) for _, group in groups]
    counter = Counter(num_implications)
    counter.update({0: cf_length - len(num_implications)})
    return counter

def get_implications_histograms(datasets: List[Dataset], cf_ds: Dataset) -> plt.Figure:
    """
    Produces a figure with one histogram per split showing implications distribution.
    """
    splits = ['English Present', 'English Absent', 'Spanish Present', 'Spanish Absent']
    langs = ['en', 'en', 'es', 'es']
    presences = ['present', 'absent', 'present', 'absent']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    cf_length = len(cf_ds)

    # Determine global x/y limits across all splits
    all_keys = []
    all_values = []
    distributions = []
    for ds in datasets:
        dist = get_num_implications_distribution(ds, cf_length)
        distributions.append(dist)
        all_keys.extend(dist.keys())
        all_values.extend(dist.values())

    if all_keys:
        xmin, xmax = min(all_keys), max(all_keys)
        ymax = max(all_values)
    else:
        xmin, xmax, ymax = 0, 0, 0

    for i, dist in enumerate(distributions):
        ax = axes[i]
        color = 'blue' if langs[i] == 'en' else 'orange'
        hatch = '.' if presences[i] == 'absent' else ''
        keys = list(range(xmin, xmax + 1))
        values = [dist.get(k, 0) for k in keys]
        bars = ax.bar(keys, values, color=color, hatch=hatch, edgecolor='black' if hatch else None)
        # Make hatching transparent
        if hatch:
            for bar in bars:
                bar.set_alpha(0.7)

        ax.set_title(splits[i])
        ax.set_xlabel('Number of implications')
        ax.set_ylabel('Number of counterfact rows')
        ax.set_xlim(xmin - 0.5, xmax + 0.5)
        ax.set_ylim(0, ymax * 1.05 if ymax > 0 else 1)

    plt.tight_layout()
    return fig