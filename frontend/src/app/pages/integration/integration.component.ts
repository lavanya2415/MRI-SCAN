import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ApiService } from '../../services/api.service';
import { IntegrationTemplatesResponse, ModelStatus } from '../../models/api.models';

@Component({
  selector: 'app-integration',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './integration.component.html',
  styleUrl: './integration.component.css',
})
export class IntegrationComponent implements OnInit {
  private readonly api = inject(ApiService);

  readonly loading = signal(true);
  readonly error = signal<string | null>(null);
  readonly status = signal<ModelStatus | null>(null);
  readonly templates = signal<IntegrationTemplatesResponse | null>(null);
  readonly copied = signal<string | null>(null);

  ngOnInit(): void {
    this.refresh();
  }

  refresh(): void {
    this.loading.set(true);
    this.error.set(null);
    this.api.getModelStatus().subscribe({
      next: (st) => {
        this.status.set(st);
        this.loading.set(false);
      },
      error: () => {
        this.error.set('Unable to reach the Python backend at http://127.0.0.1:8000.');
        this.loading.set(false);
      },
    });
    this.api.getIntegrationTemplates().subscribe({
      next: (tpl) => this.templates.set(tpl),
      error: () => this.templates.set(null),
    });
  }

  get modelConfigJson(): string {
    const tpl = this.templates()?.model_config_template;
    return tpl ? JSON.stringify(tpl, null, 2) : '';
  }

  get evalResultsJson(): string {
    const tpl = this.templates()?.evaluation_results_template;
    return tpl ? JSON.stringify(tpl, null, 2) : '';
  }

  copyJson(label: string, content: string): void {
    if (!content) return;
    navigator.clipboard.writeText(content).then(() => {
      this.copied.set(label);
      setTimeout(() => {
        if (this.copied() === label) {
          this.copied.set(null);
        }
      }, 2400);
    });
  }

  downloadJson(filename: string, content: string): void {
    if (!content) return;
    const blob = new Blob([content], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }
}
