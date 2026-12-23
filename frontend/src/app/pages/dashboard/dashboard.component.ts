import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';
import { ApiService } from '../../services/api.service';
import { DashboardResponse } from '../../models/api.models';

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [CommonModule, RouterLink],
  templateUrl: './dashboard.component.html',
  styleUrl: './dashboard.component.css',
})
export class DashboardComponent implements OnInit {
  private readonly api = inject(ApiService);

  readonly loading = signal(true);
  readonly error = signal<string | null>(null);
  readonly data = signal<DashboardResponse | null>(null);

  ngOnInit(): void {
    this.loadDashboard();
  }

  loadDashboard(): void {
    this.loading.set(true);
    this.error.set(null);
    this.api.getDashboard().subscribe({
      next: (res) => {
        this.data.set(res);
        this.loading.set(false);
      },
      error: () => {
        this.error.set(
          'Unable to reach the Python FastAPI backend at http://127.0.0.1:8000. Start the backend server and click Retry.',
        );
        this.loading.set(false);
      },
    });
  }

  get exportCsvUrl(): string {
    return this.api.getExportCsvUrl();
  }

  formatDate(iso: string): string {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return iso;
    return dt.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  }

  statusLabel(status: string): string {
    switch (status) {
      case 'completed':
        return 'Analyzed';
      case 'awaiting_model':
        return 'Awaiting Model';
      case 'awaiting_config':
        return 'Awaiting Config';
      case 'error':
        return 'Error';
      default:
        return 'Uploaded';
    }
  }

  statusClass(status: string): string {
    switch (status) {
      case 'completed':
        return 'badge-success';
      case 'awaiting_model':
      case 'awaiting_config':
        return 'badge-warning';
      case 'error':
        return 'badge-danger';
      default:
        return 'badge-info';
    }
  }
}
