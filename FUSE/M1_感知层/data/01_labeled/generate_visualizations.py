#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate visualization charts for deepseek labeling project"""

import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path
from collections import Counter

# Set Chinese font support
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# Load data
quality_report = json.load(open('FUSE/M1_感知层/data/01_labeled/deepseek/quality_report.json', 'r', encoding='utf-8'))
structure_overview = json.load(open('FUSE/M1_感知层/data/01_labeled/deepseek/structure_overview.json', 'r', encoding='utf-8'))

# Create charts directory
charts_dir = Path('FUSE/M1_感知层/data/01_labeled/deepseek/charts')
charts_dir.mkdir(parents=True, exist_ok=True)

print("Generating visualization charts...")

# ===== Chart 1: Confusion Matrix Heatmap =====
print("[1/5] Confusion matrix heatmap...")
cm_data = quality_report['confusion_matrix']
cm = np.array(cm_data['matrix'])
labels = cm_data['labels']

fig, ax = plt.subplots(figsize=(12, 10))
cmap = plt.get_cmap('Blues')
im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
ax.figure.colorbar(im, ax=ax)

# Set ticks and labels
ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=labels, yticklabels=labels,
       ylabel='True Label',
       xlabel='Predicted Label',
       title='Confusion Matrix - Fine Intent Classification (13 Classes)')

# Rotate the tick labels for better readability
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Add text annotations
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")

plt.tight_layout()
plt.savefig(charts_dir / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: confusion_matrix.png")

# ===== Chart 2: Intent Distribution (Bar Chart) =====
print("[2/5] Intent distribution bar chart...")
intent_dist = structure_overview['intent_distribution']
labels_intents = intent_dist['labels']
counts = intent_dist['counts']

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(labels_intents, counts, color='steelblue', edgecolor='black')
ax.set_xlabel('Fine Intent Class')
ax.set_ylabel('Count')
ax.set_title('Distribution of Fine Intent Labels (13 Classes)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(charts_dir / 'intent_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: intent_distribution.png")

# ===== Chart 3: Emotion Distribution (Bar Chart) =====
print("[3/5] Emotion distribution bar chart...")
emotion_dist = structure_overview['emotion_distribution']
labels_emotions = emotion_dist['labels']
counts_emotions = emotion_dist['counts']

fig, ax = plt.subplots(figsize=(10, 5))
cmap = plt.get_cmap('Set3')
colors = cmap(np.linspace(0, 1, len(labels_emotions)))
bars = ax.bar(labels_emotions, counts_emotions, color=colors, edgecolor='black')
ax.set_xlabel('Emotion Class')
ax.set_ylabel('Count')
ax.set_title('Distribution of Emotion Labels (6 Classes)')
plt.tight_layout()
plt.savefig(charts_dir / 'emotion_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: emotion_distribution.png")

# ===== Chart 4: F1 Trend Across Cycles =====
print("[4/5] F1 trend line chart...")
f1_trend = quality_report['f1_trend']
cycles = f1_trend['cycles']
f1_intent = f1_trend['f1_intent_scores']
f1_emotion = f1_trend['f1_emotion_scores']

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(cycles, f1_intent, marker='o', linewidth=2, label='Intent F1', color='steelblue')
ax.plot(cycles, f1_emotion, marker='s', linewidth=2, label='Emotion F1', color='darkorange')
ax.set_xlabel('Training Cycle')
ax.set_ylabel('F1 Score')
ax.set_title('F1 Score Trend Across FUSE Training Cycles')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim(0.5, 0.9)
plt.tight_layout()
plt.savefig(charts_dir / 'f1_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: f1_trend.png")

# ===== Chart 5: Confidence Distribution (Pie Chart) =====
print("[5/5] Confidence distribution pie chart...")
confidence_dist = quality_report['confidence_distribution']
labels_conf = list(confidence_dist.keys())
sizes = list(confidence_dist.values())
colors_pie = ['#4CAF50', '#FFC107', '#2196F3', '#F44336']  # Green, Yellow, Blue, Red
explode = (0.05, 0.05, 0.05, 0.05)  # Explode all slices slightly

fig, ax = plt.subplots(figsize=(8, 8))
result = ax.pie(sizes, explode=explode, labels=labels_conf,
                colors=colors_pie, autopct='%1.1f%%',
                shadow=True, startangle=90)
ax.set_title('Confidence Distribution - Data Quality Assessment')

# Equal aspect ratio ensures pie is drawn as a circle
ax.axis('equal')

# Make the percent text bold and larger (result is a tuple with varying length)
if len(result) >= 3:
    for autotext in result[2]:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(12)

plt.tight_layout()
plt.savefig(charts_dir / 'confidence_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: confidence_distribution.png")

print("\n[OK] All visualization charts generated successfully!")
print(f"Charts directory: {charts_dir.absolute()}")
