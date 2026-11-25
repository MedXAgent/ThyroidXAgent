import { buildApiUrl } from './config';

async function parseResponse(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = payload?.detail?.error || payload?.error || {};
    throw new Error(error.message || `Request failed: ${response.status}`);
  }
  return payload;
}

export async function getHealth() {
  return parseResponse(await fetch(buildApiUrl('/api/health')));
}

export async function getReportTemplateProfiles() {
  return parseResponse(await fetch(buildApiUrl('/api/report-template-profiles')));
}

// Experimental template-bank import (thyrgagent.template_builder)
async function parseImportResponse(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Request failed: ${response.status}`);
  }
  return payload;
}

export async function importReportCorpus({ file, name, label, centerScope }) {
  const form = new FormData();
  form.append('file', file);
  form.append('name', name);
  form.append('label', label || '');
  form.append('center_scope', centerScope || '');
  return parseImportResponse(await fetch(buildApiUrl('/api/template-banks/import'), { method: 'POST', body: form }));
}

export async function getCorpusImportSettings() {
  return parseImportResponse(await fetch(buildApiUrl('/api/template-banks/settings')));
}

export async function getCorpusImportStatus(jobId) {
  return parseImportResponse(await fetch(buildApiUrl(`/api/template-banks/import/${encodeURIComponent(jobId)}`)));
}

export async function sendChat({ sessionId, message, activeJobId, activeCaseId, selectedFiles }) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 70000);
  try {
    return parseResponse(await fetch(buildApiUrl('/api/chat'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        session_id: sessionId || 'online-workbench',
        message,
        active_job_id: activeJobId || null,
        active_case_id: activeCaseId || null,
        selected_files: selectedFiles || [],
      }),
    }));
  } catch (error) {
    if (error?.name === 'AbortError') {
      throw new Error('The Agent response timed out. Check the Online backend LLM configuration and try again.');
    }
    throw error;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function getChatHistory(sessionId) {
  return parseResponse(await fetch(buildApiUrl(`/api/chat/${encodeURIComponent(sessionId)}`)));
}

export async function stageSessionFiles(sessionId, files) {
  const form = new FormData();
  files.forEach((file) => form.append('files', file));
  return parseResponse(await fetch(buildApiUrl(`/api/session-files/${encodeURIComponent(sessionId)}`), {
    method: 'POST',
    body: form,
  }));
}

export async function getSessionFiles(sessionId) {
  return parseResponse(await fetch(buildApiUrl(`/api/session-files/${encodeURIComponent(sessionId)}`)));
}

export async function createAgentRun({ sessionId, message, activeJobId, activeCaseId, selectedFiles }) {
  return parseResponse(await fetch(buildApiUrl('/api/agent/runs'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      message,
      active_job_id: activeJobId || null,
      active_case_id: activeCaseId || null,
      selected_files: selectedFiles || [],
    }),
  }));
}

export async function getAgentRuns(sessionId) {
  return parseResponse(await fetch(buildApiUrl(`/api/agent/runs?session_id=${encodeURIComponent(sessionId)}`)));
}

export async function getAgentRun(runId) {
  return parseResponse(await fetch(buildApiUrl(`/api/agent/runs/${encodeURIComponent(runId)}`)));
}

export function buildAgentRunEventsUrl(runId, after = 0) {
  return buildApiUrl(`/api/agent/runs/${encodeURIComponent(runId)}/events?after=${after}`);
}

export async function createJob({ files, stagedFiles, caseId, sessionId, prompt, workflowMode, reportTemplateProfile }) {
  const form = new FormData();
  (files || []).forEach((file) => form.append('files', file));
  form.append('staged_file_ids', JSON.stringify((stagedFiles || []).map((file) => file.file_id)));
  form.append('case_id', caseId || '');
  form.append('session_id', sessionId || 'online-workbench');
  form.append('prompt', prompt || '');
  form.append('workflow_mode', workflowMode || 'report');
  form.append('report_template_profile', reportTemplateProfile || 'default');
  form.append('overwrite', 'true');
  return parseResponse(await fetch(buildApiUrl('/api/jobs'), { method: 'POST', body: form }));
}

export async function getJob(jobId) {
  return parseResponse(await fetch(buildApiUrl(`/api/jobs/${jobId}`)));
}

export async function getEvents(jobId) {
  return parseResponse(await fetch(buildApiUrl(`/api/jobs/${jobId}/events`)));
}

export function buildJobEventsUrl(jobId, after = 0) {
  return buildApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/events/stream?after=${after}`);
}

export async function approveJob(jobId) {
  return parseResponse(await fetch(buildApiUrl(`/api/jobs/${jobId}/approve`), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reason: 'approved in Online Workbench' }),
  }));
}

export async function getResult(jobId) {
  return parseResponse(await fetch(buildApiUrl(`/api/jobs/${jobId}/result`)));
}
