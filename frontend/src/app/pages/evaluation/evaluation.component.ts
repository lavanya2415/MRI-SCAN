import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';
import { ApiService } from '../../services/api.service';
import { EvaluationResponse } from '../../models/api.models';

@Component({
  selector: 'app-evaluation',
  standalone: true,
  imports: [CommonModule, RouterLink],
  templateUrl: './evaluation.component.html',
  styleUrl: './evaluation.component.css',
})
export class EvaluationComponent implements OnInit {
  private readonly api = inject(ApiService);

  readonly loading = signal(true);
  readonly error = signal<string | null>(null);
  readonly evaluation = signal<EvaluationResponse | null>(null);
  readonly matrixView = signal<'interactive' | 'matplotlib'>('interactive');

  ngOnInit(): void {
    this.loadEvaluation();
  }

  loadEvaluation(): void {
    this.loading.set(true);
    this.error.set(null);
    this.api.getEvaluation().subscribe({
      next: (res) => {
        this.evaluation.set(res);
        this.loading.set(false);
      },
      error: () => {
        this.error.set('Unable to reach the Python backend to load evaluation metrics.');
        this.loading.set(false);
      },
    });
  }

  get confusionMatrixPngUrl(): string {
    return this.api.getConfusionMatrixPngUrl();
  }

  formatMetric(value: number | null | undefined): string {
    if (value === null || value === undefined || Number.isNaN(value)) {
      return '—';
    }
    const pct = value <= 1 ? value * 100 : value;
    return `${pct.toFixed(2)}%`;
  }

  rawMetric(value: number | null | undefined): string {
    if (value === null || value === undefined || Number.isNaN(value)) {
      return 'Not supplied';
    }
    return value.toFixed(4);
  }

  get maxMatrixValue(): number {
    const cm = this.evaluation()?.confusion_matrix;
    if (!cm || cm.length === 0) return 1;
    let maxVal = 0;
    for (const row of cm) {
      for (const cell of row) {
        if (cell > maxVal) maxVal = cell;
      }
    }
    return maxVal || 1;
  }

  cellBg(value: number): string {
    const intensity = Math.min(1, Math.max(0.06, value / this.maxMatrixValue));
    return `rgba(29, 78, 216, ${0.08 + intensity * 0.84})`;
  }

  cellColor(value: number): string {
    return value / this.maxMatrixValue > 0.52 ? '#FFFFFF' : '#0B1F3A';
  }
}
