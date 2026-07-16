export const API_BASE_URL = (import.meta.env.VITE_THYRG_API_BASE_URL || '').replace(/\/$/, '');

export function buildApiUrl(path) {
  return API_BASE_URL ? `${API_BASE_URL}${path}` : path;
}

export function buildStaticImageUrl(path) {
  if (!path) return '';
  return buildApiUrl(`/api/files?path=${encodeURIComponent(path)}`);
}
