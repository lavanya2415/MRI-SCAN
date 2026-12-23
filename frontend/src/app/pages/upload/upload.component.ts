import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router, RouterLink } from '@angular/router';
import { ApiService } from '../../services/api.service';
import { ModelStatus, ScanRecord } from '../../models/api.models';

@Component({
  selector: 'app-upload',
  standalone: true,
  imports: [CommonModule, RouterLink],
  templateUrl: './upload.component.html',
  styleUrl: './upload.component.css',
})
export class UploadComponent implements OnInit {
  private readonly api = inject(ApiService);
  private readonly router = inject(Router);

  readonly modelStatus = signal<ModelStatus | null>(null);
  readonly dragActive = signal(false);
  readonly uploading = signal(false);
  readonly analyzing = signal(false);
  readonly error = signal<string | null>(null);
  readonly uploadedScan = signal<ScanRecord | null>(null);
  readonly localPreviewUrl = signal<string | null>(null);

  readonly allowedExtensions = ['png', 'jpg', 'jpeg'];

  ngOnInit(): void {
    this.api.getModelStatus().subscribe({
      next: (status) => this.modelStatus.set(status),
      error: () => this.modelStatus.set(null),
    });
  }

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    event.stopPropagation();
    this.dragActive.set(true);
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    event.stopPropagation();
    this.dragActive.set(false);
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    event.stopPropagation();
    this.dragActive.set(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      this.handleFile(file);
    }
  }

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (file) {
      this.handleFile(file);
    }
    input.value = '';
  }

  private handleFile(file: File): void {
    this.error.set(null);
    this.uploadedScan.set(null);

    const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
    if (!this.allowedExtensions.includes(ext)) {
      this.error.set(
        `Unsupported format ".${ext || 'unknown'}". Please upload a PNG, JPG, or JPEG brain MRI image.`,
      );
      return;
    }

    if (file.size === 0) {
      this.error.set('The selected file is empty.');
      return;
    }

    if (file.size > 20 * 1024 * 1024) {
      this.error.set('File exceeds the 20 MB upload limit.');
      return;
    }

    // Immediate client-side preview
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        this.localPreviewUrl.set(reader.result);
      }
    };
    reader.readAsDataURL(file);

    // Send to Python backend for validation, OpenCV/Pillow/NumPy inspection & safe storage
    this.uploading.set(true);
    this.api.uploadScan(file).subscribe({
      next: (record) => {
        this.uploadedScan.set(record);
        this.uploading.set(false);
      },
      error: (err) => {
        this.uploading.set(false);
        this.localPreviewUrl.set(null);
        const detail = err?.error?.detail;
        this.error.set(
          typeof detail === 'string'
            ? detail
            : 'Upload failed. Ensure the Python FastAPI backend is running on port 8000.',
        );
      },
    });
  }

  analyzeCurrentScan(): void {
    const scan = this.uploadedScan();
    if (!scan) return;
    this.error.set(null);
    this.analyzing.set(true);
    this.api.analyzeScan(scan.scan_id).subscribe({
      next: (updated) => {
        this.analyzing.set(false);
        this.router.navigate(['/results', updated.scan_id]);
      },
      error: (err) => {
        this.analyzing.set(false);
        this.error.set(err?.error?.detail || 'Failed to execute analysis request.');
      },
    });
  }

  resetUpload(): void {
    this.uploadedScan.set(null);
    this.localPreviewUrl.set(null);
    this.error.set(null);
  }
}
