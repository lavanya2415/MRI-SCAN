import { Routes } from '@angular/router';

export const routes: Routes = [
  {
    path: '',
    loadComponent: () =>
      import('./pages/dashboard/dashboard.component').then((m) => m.DashboardComponent),
  },
  {
    path: 'upload',
    loadComponent: () =>
      import('./pages/upload/upload.component').then((m) => m.UploadComponent),
  },
  {
    path: 'results',
    loadComponent: () =>
      import('./pages/results/results.component').then((m) => m.ResultsComponent),
  },
  {
    path: 'results/:scanId',
    loadComponent: () =>
      import('./pages/results/results.component').then((m) => m.ResultsComponent),
  },
  {
    path: 'evaluation',
    loadComponent: () =>
      import('./pages/evaluation/evaluation.component').then((m) => m.EvaluationComponent),
  },
  {
    path: 'integration',
    loadComponent: () =>
      import('./pages/integration/integration.component').then((m) => m.IntegrationComponent),
  },
  {
    path: '**',
    redirectTo: '',
  },
];
