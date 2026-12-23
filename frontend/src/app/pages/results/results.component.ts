import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';
import { ApiService } from '../../services/api.service';
import { ScanRecord } from '../../models/api.models';

@Component({
  selector: 'app-results',
  standalone: true,
  imports: [CommonModule, FormsModule, RouterLink],
  templateUrl: './results.component.html',
  styleUrl: './results.component.css',
})
export class ResultsComponent implements OnInit {
  private readonly api = inject(ApiService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);

  readonly scans = signal<ScanRecord[]>([]);
  readonly activeScan = signal<ScanRecord | null>(null);
  readonly loading = signal(true);
  readonly analyzing = signal(false);
  readonly savingReview = signal(false);
  readonly deleting = signal(false);
  readonly error = signal<string | null>(null);
  readonly toast = signal<string | null>(null);

  // Display-only image viewer adjustments (never modifies stored image or model input)
  readonly brightness = signal(100);
  readonly contrast = signal(100);
  readonly zoom = signal(100);
  readonly inverted = signal(false);

  // Manual radiologist review form
  reviewStatus: 'pending_review' | 'reviewed' | 'needs_followup' = 'pending_review';
  reviewNotes = '';

  ngOnInit(): void {
    this.route.paramMap.subscribe((params) => {
      const requestedId = params.get('scanId');
      this.loadScans(requestedId);
    });
  }

  loadScans(preferredId?: string | null): void {
    this.loading.set(true);
    this.error.set(null);
    this.api.getScans().subscribe({
      next: (res) => {
        this.scans.set(res.scans);
        if (res.scans.length === 0) {
          this.activeScan.set(null);
        } else {
          const found = preferredId
            ? res.scans.find((s) => s.scan_id === preferredId)
            : res.scans[0];
          this.selectScan(found ?? res.scans[0], false);
        }
        this.loading.set(false);
      },
      error: () => {
        this.error.set('Could not load scan records from the Python backend.');
        this.loading.set(false);
      },
    });
  }

  selectScan(scan: ScanRecord, navigate = true): void {
    this.activeScan.set(scan);
    this.reviewStatus =
      scan.radiologist_status === 'reviewed' || scan.radiologist_status === 'needs_followup'
        ? scan.radiologist_status
        : 'pending_review';
    this.reviewNotes = scan.radiologist_notes ?? '';
    this.resetViewer();
    if (navigate) {
      this.router.navigate(['/results', scan.scan_id]);
    }
  }

  runAnalysis(): void {
    const scan = this.activeScan();
    if (!scan) return;
    this.analyzing.set(true);
    this.error.set(null);
    this.api.analyzeScan(scan.scan_id).subscribe({
      next: (updated) => {
        this.analyzing.set(false);
        this.replaceScan(updated);
        this.showToast('Analysis status and structured summary updated.');
      },
      error: (err) => {
        this.analyzing.set(false);
        this.error.set(err?.error?.detail || 'Failed to analyze scan.');
      },
    });
  }

  saveRadiologistReview(): void {
    const scan = this.activeScan();
    if (!scan) return;
    this.savingReview.set(true);
    this.error.set(null);
    this.api
      .updateRadiologistReview(scan.scan_id, this.reviewStatus, this.reviewNotes)
      .subscribe({
        next: (updated) => {
          this.savingReview.set(false);
          this.replaceScan(updated);
          this.showToast('Radiologist review note saved.');
        },
        error: () => {
          this.savingReview.set(false);
          this.error.set('Failed to save radiologist review update.');
        },
      });
  }

  deleteCurrentScan(): void {
    const scan = this.activeScan();
    if (!scan) return;
    if (!confirm(`Delete scan ${scan.scan_id} (${scan.metadata.filename})?`)) return;
    this.deleting.set(true);
    this.api.deleteScan(scan.scan_id).subscribe({
      next: () => {
        this.deleting.set(false);
        const remaining = this.scans().filter((s) => s.scan_id !== scan.scan_id);
        this.scans.set(remaining);
        if (remaining.length > 0) {
          this.selectScan(remaining[0], true);
        } else {
          this.activeScan.set(null);
          this.router.navigate(['/results']);
        }
        this.showToast('Scan deleted.');
      },
      error: () => {
        this.deleting.set(false);
        this.error.set('Failed to delete scan.');
      },
    });
  }

  copySummary(): void {
    const text = this.activeScan()?.summary?.formatted_text;
    if (!text) return;
    navigator.clipboard.writeText(text).then(() => {
      this.showToast('Structured review summary copied to clipboard.');
    });
  }

  downloadSummary(): void {
    const scan = this.activeScan();
    if (!scan?.summary?.formatted_text) return;
    const blob = new Blob([scan.summary.formatted_text], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${scan.scan_id}_review_summary.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }

  resetViewer(): void {
    this.brightness.set(100);
    this.contrast.set(100);
    this.zoom.set(100);
    this.inverted.set(false);
  }

  toggleInvert(): void {
    this.inverted.update((v) => !v);
  }

  get imageFilterStyle(): string {
    return `brightness(${this.brightness()}%) contrast(${this.contrast()}%) invert(${this.inverted() ? 100 : 0}%)`;
  }

  get exportCsvUrl(): string {
    return this.api.getExportCsvUrl();
  }

  formatDate(iso: string | null | undefined): string {
    if (!iso) return '—';
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return iso;
    return dt.toLocaleString();
  }

  private replaceScan(updated: ScanRecord): void {
    this.activeScan.set(updated);
    this.scans.update((list) =>
      list.map((s) => (s.scan_id === updated.scan_id ? updated : s)),
    );
  }

  private showToast(msg: string): void {
    this.toast.set(msg);
    setTimeout(() => {
      if (this.toast() === msg) {
        this.toast.set(null);
      }
    }, 3200);
  }
}
