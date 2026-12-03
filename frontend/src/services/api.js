/**
 * API Service Client for TerraSpectra Backend.
 */

import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const apiService = {
  async getStatus() {
    const response = await apiClient.get('/status');
    return response.data;
  },

  async getSpectralSignatures() {
    const response = await apiClient.get('/spectral/signatures');
    return response.data;
  },

  async getWavelengths() {
    const response = await apiClient.get('/spectral/wavelengths');
    return response.data;
  },

  async getFarmGeoJSON() {
    const response = await apiClient.get('/farm/geojson');
    return response.data;
  },

  async getPCASummary() {
    const response = await apiClient.get('/pipeline/pca-summary');
    return response.data;
  },

  async triggerSimulation(seed = null, foci = 3) {
    const response = await apiClient.post('/pipeline/simulate', null, {
      params: { seed, foci },
    });
    return response.data;
  },

  // 3D-CNN Model API
  async getModelArchitecture() {
    const response = await apiClient.get('/model/architecture');
    return response.data;
  },

  async trainStep(epochs = 1) {
    const response = await apiClient.post('/model/train-step', null, {
      params: { epochs },
    });
    return response.data;
  },

  async predictSceneRisk() {
    const response = await apiClient.post('/model/predict-scene');
    return response.data;
  },

  // Mid-Project Review Audit & Deck.gl Heatmap API
  async getFarmHeatmap() {
    const response = await apiClient.get('/farm/heatmap');
    return response.data;
  },

  async getMidProjectReviewAudit() {
    const response = await apiClient.get('/audit/mid-project-review');
    return response.data;
  },

  // Vision Transformer & Benchmarking API
  async getHybridArchitecture() {
    const response = await apiClient.get('/model/hybrid-architecture');
    return response.data;
  },

  async getSpectralAttentionMatrix() {
    const response = await apiClient.get('/model/spectral-attention');
    return response.data;
  },

  async getModelBenchmark() {
    const response = await apiClient.get('/model/benchmark');
    return response.data;
  },

  // Tiling Engine & Temporal Progression API (Week 4)
  async getTemporalTimeline() {
    const response = await apiClient.get('/temporal/timeline');
    return response.data;
  },

  async getTemporalSequence() {
    const response = await apiClient.get('/temporal/sequence');
    return response.data;
  },

  async executeTileAndStitch() {
    const response = await apiClient.post('/pipeline/tile-and-stitch');
    return response.data;
  },

  async getMicroclimateRisk(days = 7) {
    const response = await apiClient.get('/simulation/microclimate-risk', {
      params: { days },
    });
    return response.data;
  },

  async getYieldAndCarbonROI(params = {}) {
    const response = await apiClient.get('/analytics/yield-and-carbon-roi', {
      params,
    });
    return response.data;
  },

  async getCloudMaskQA(cloudCoverFraction = 0.12) {
    const response = await apiClient.get('/pipeline/cloud-mask-qa', {
      params: { cloud_cover_fraction: cloudCoverFraction },
    });
    return response.data;
  },

  async getDroneMissionPlan(params = {}) {
    const response = await apiClient.get('/export/drone-mission', {
      params,
    });
    return response.data;
  },

  async getDriftMonitor(driftSeverity = 0.15) {
    const response = await apiClient.get('/model/drift-monitor', {
      params: { drift_severity: driftSeverity },
    });
    return response.data;
  },

  async getEdgeQuantizationProfile(targetDevice = 'jetson_orin_nano') {
    const response = await apiClient.get('/model/edge-quantization', {
      params: { target_device: targetDevice },
    });
    return response.data;
  },

  async getBiophysicalIndices() {
    const response = await apiClient.get('/spectral/biophysical-indices');
    return response.data;
  },
};

export default apiService;
