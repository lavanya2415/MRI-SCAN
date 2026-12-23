import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { ApiService } from './services/api.service';
import { ModelStatus } from './models/api.models';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, RouterOutlet, RouterLink, RouterLinkActive],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit {
  private readonly api = inject(ApiService);

  readonly mobileMenuOpen = signal(false);
  readonly backendOnline = signal<boolean | null>(null);
  readonly modelStatus = signal<ModelStatus | null>(null);

  ngOnInit(): void {
    this.checkHealth();
  }

  checkHealth(): void {
    this.api.getHealth().subscribe({
      next: (res) => {
        this.backendOnline.set(true);
        this.modelStatus.set(res.model_status);
      },
      error: () => {
        this.backendOnline.set(false);
        this.modelStatus.set(null);
      },
    });
  }

  toggleMobileMenu(): void {
    this.mobileMenuOpen.update((v) => !v);
  }

  closeMobileMenu(): void {
    this.mobileMenuOpen.set(false);
  }
}
