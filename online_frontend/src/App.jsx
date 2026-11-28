import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  Bot,
  Brain,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Circle,
  CircleCheck,
  ClipboardCheck,
  Database,
  FileText,
  Filter,
  HardDrive,
  ImagePlus,
  Images,
  Layers3,
  LayoutTemplate,
  Loader2,
  MessageSquarePlus,
  MessageSquareText,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  Search,
  Send,
  ShieldCheck,
  Sun,
  UploadCloud,
  User,
  Video,
  Wrench,
} from 'lucide-react';
import {
  approveJob,
  buildAgentRunEventsUrl,
  buildJobEventsUrl,
  createAgentRun,
  createJob,
  getAgentRun,
  getAgentRuns,
  getChatHistory,
  getHealth,
  getJob,
  getResult,
  getReportTemplateProfiles,
  getCorpusImportSettings,
  getCorpusImportStatus,
  getSessionFiles,
  importReportCorpus,
  stageSessionFiles,
} from './api';
import { buildStaticImageUrl } from './config';
import EvidencePanel from './components/EvidencePanel';
import ReportViewer from './components/ReportViewer';
import { useSafetyReview } from './components/SafetyReview';

const INITIAL_MESSAGES = [
  {
    key: 'welcome',
    role: 'agent',
    content: 'Upload thyroid ultrasound images or video here. I can prepare region-diverse video keyframes before starting the evidence-backed report workflow.',
  },
];

export default function App() {
  const [theme, setTheme] = useState(getInitialTheme);
  const [sessionId, setSessionId] = useState(getOrCreateSessionId);
  const [knownSessions, setKnownSessions] = useState(getKnownSessionIds);
  const [health, setHealth] = useState(null);
  const [stagedFiles, setStagedFiles] = useState([]);
  const [stagingBusy, setStagingBusy] = useState(false);
  const [caseId, setCaseId] = useState(`case-${Date.now()}`);
  const [prompt, setPrompt] = useState('');
  const [workflowMode] = useState('report');
  const [reportTemplateProfiles, setReportTemplateProfiles] = useState([]);
  const [reportTemplateProfile, setReportTemplateProfile] = useState('default');
  const [job, setJob] = useState(null);
  const [events, setEvents] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [agentBusy, setAgentBusy] = useState(false);
  const [chatMessages, setChatMessages] = useState(INITIAL_MESSAGES);
  const [activeWorkspace, setActiveWorkspace] = useState('chat');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [activeHighlight, setActiveHighlight] = useState(null);
  const fileInputRef = useRef(null);
  const chatThreadRef = useRef(null);
  const agentEventSourceRef = useRef(null);
  const jobEventSourceRef = useRef(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  useEffect(() => {
    let cancelled = false;
    getHealth().then(setHealth).catch((err) => setError(err.message));
    getReportTemplateProfiles()
      .then((payload) => {
        setReportTemplateProfiles(payload.profiles || []);
        setReportTemplateProfile((current) => current || payload.default || 'default');
      })
      .catch((err) => setError(err.message));
    Promise.all([getChatHistory(sessionId), getSessionFiles(sessionId), getAgentRuns(sessionId)])
      .then(([conversation, staged, runs]) => {
        if (cancelled) return;
        const stored = (conversation.messages || []).map((message, index) => ({
          key: `stored-${index}-${message.timestamp || index}`,
          role: message.role === 'assistant' ? 'agent' : 'user',
          content: message.content,
          agentEvents: message.events || [],
          action: isReportWorkflowAction(message.action) ? 'start_workflow' : undefined,
        }));
        setStagedFiles(restoreSelectedFiles(conversation, staged.files || []));
        const activeRun = [...(runs.runs || [])].reverse().find((run) => ['queued', 'running'].includes(run.status));
        if (activeRun) {
          const messageKey = `agent-run-${activeRun.run_id}`;
          setAgentBusy(true);
          setChatMessages([
            ...INITIAL_MESSAGES,
            ...stored,
            {
              key: messageKey,
              role: 'agent',
              content: 'Restoring the active Agent run...',
              agentEvents: [],
              streaming: true,
            },
          ]);
          connectAgentRun(activeRun.run_id, messageKey);
        } else if (stored.length) {
          setChatMessages([...INITIAL_MESSAGES, ...stored]);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      agentEventSourceRef.current?.close();
      jobEventSourceRef.current?.close();
    };
  }, [sessionId]);

  useEffect(() => {
    const thread = chatThreadRef.current;
    if (!thread) return;
    thread.scrollTo({ top: thread.scrollHeight, behavior: 'smooth' });
  }, [chatMessages, events.length]);

  useEffect(() => {
    if (!job?.job_id || ['failed', 'finalized'].includes(job.status)) return undefined;
    let cancelled = false;
    const source = new EventSource(buildJobEventsUrl(job.job_id));
    jobEventSourceRef.current?.close();
    jobEventSourceRef.current = source;

    async function refreshJob(event) {
      if (event) setEvents((current) => appendUniqueJobEvent(current, event));
      try {
        const nextJob = await getJob(job.job_id);
        if (cancelled) return;
        setJob(nextJob);
        if (nextJob.status === 'awaiting_human') {
          appendMessage({
            key: `${nextJob.job_id}-plan-ready`,
            role: 'agent',
            action: 'approve_plan',
            content: 'The diagnostic plan is ready. Approve it to run the tool workflow and generate the report.',
          });
        }
        if (nextJob.status === 'finalized') {
          const nextResult = await getResult(job.job_id);
          if (cancelled) return;
          setResult(nextResult);
          appendMessage({
            key: `${nextJob.job_id}-review-ready`,
            role: 'agent',
            action: 'enter_review',
            content: 'Report generation is complete. The report is grounded in the workflow evidence and is ready for manual review.',
          });
          source.close();
          if (jobEventSourceRef.current === source) jobEventSourceRef.current = null;
        }
      } catch (err) {
        if (!cancelled) setError(err.message);
      }
    }

    source.onmessage = (messageEvent) => {
      const event = JSON.parse(messageEvent.data || '{}');
      refreshJob(event);
    };
    source.onerror = () => {
      refreshJob();
    };
    refreshJob();
    return () => {
      cancelled = true;
      source.close();
      if (jobEventSourceRef.current === source) jobEventSourceRef.current = null;
    };
  }, [job?.job_id]);

  function appendMessage(message) {
    setChatMessages((messages) => {
      if (message.key && messages.some((item) => item.key === message.key)) return messages;
      return [...messages, message];
    });
  }

  function updateMessage(key, updater) {
    setChatMessages((messages) => messages.map((message) => (
      message.key === key ? updater(message) : message
    )));
  }

  function startNewSession() {
    switchSession(createSessionId());
  }

  function switchSession(nextSessionId) {
    if (!nextSessionId || nextSessionId === sessionId) return;
    agentEventSourceRef.current?.close();
    agentEventSourceRef.current = null;
    jobEventSourceRef.current?.close();
    jobEventSourceRef.current = null;
    registerSessionId(nextSessionId);
    window.localStorage.setItem(SESSION_STORAGE_KEY, nextSessionId);
    setKnownSessions(getKnownSessionIds());
    setStagedFiles([]);
    setPrompt('');
    setCaseId(`case-${Date.now()}`);
    setJob(null);
    setEvents([]);
    setResult(null);
    setError('');
    setBusy(false);
    setAgentBusy(false);
    setStagingBusy(false);
    setActiveWorkspace('chat');
    setActiveHighlight(null);
    setChatMessages(INITIAL_MESSAGES);
    if (fileInputRef.current) fileInputRef.current.value = '';
    setSessionId(nextSessionId);
  }

  async function selectFiles(nextFiles) {
    const selected = Array.from(nextFiles || []);
    if (!selected.length) return;
    setStagingBusy(true);
    setError('');
    try {
      const staged = await stageSessionFiles(sessionId, selected);
      const uploaded = staged.files || [];
      setStagedFiles(uploaded);
      appendMessage({
        key: `files-${Date.now()}`,
        role: 'user',
        content: formatUploadMessage(uploaded),
        attachments: uploaded.map(toMessageAttachment),
      });
    } catch (err) {
      setError(err.message);
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = '';
      setStagingBusy(false);
    }
  }

  async function submitJob() {
    if (!stagedFiles.length) {
      appendMessage({
        key: `missing-files-${Date.now()}`,
        role: 'agent',
        content: 'Please attach ultrasound images before starting the report workflow.',
      });
      return;
    }
    setBusy(true);
    setError('');
    setResult(null);
    setEvents([]);
    setActiveWorkspace('chat');
    try {
      const created = await createJob({
        files: [],
        stagedFiles,
        caseId,
        sessionId,
        prompt,
        workflowMode,
        reportTemplateProfile,
      });
      setJob(created);
      appendMessage({
        key: `${created.job_id}-user-start`,
        role: 'user',
        content: prompt || `Start thyroid report workflow for ${created.case_id}.`,
      });
      appendMessage({
        key: `${created.job_id}-received`,
        role: 'agent',
        content: 'Case received. I am preprocessing the images and preparing the diagnostic plan.',
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function approve() {
    if (!job?.job_id) return;
    setBusy(true);
    setError('');
    try {
      const approved = await approveJob(job.job_id);
      setJob(approved);
      appendMessage({
        key: `${job.job_id}-user-approve`,
        role: 'user',
        content: 'Approve the diagnostic plan.',
      });
      appendMessage({
        key: `${job.job_id}-running`,
        role: 'agent',
        content: 'Plan approved. I am running the GPU tool workflow and will return the report when it is finalized.',
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function sendText() {
    const inputCount = stagedFiles.length;
    const text = prompt.trim() || (inputCount ? `I selected ${inputCount} ultrasound media file${inputCount > 1 ? 's' : ''}. Please inspect the current context.` : '');
    if (!text || agentBusy || stagingBusy) return;
    appendMessage({
      key: `user-${Date.now()}`,
      role: 'user',
      content: text,
      attachments: prompt.trim() ? undefined : stagedFiles.map(toMessageAttachment),
    });
    setPrompt('');
    setAgentBusy(true);
    setError('');
    try {
      const run = await createAgentRun({
        sessionId,
        message: text,
        activeJobId: job?.job_id,
        activeCaseId: job?.case_id || caseId,
        selectedFiles: stagedFiles,
      });
      const messageKey = `agent-run-${run.run_id}`;
      appendMessage({
        key: messageKey,
        role: 'agent',
        content: 'Reading session context and choosing the next action...',
        agentEvents: [],
        streaming: true,
      });
      connectAgentRun(run.run_id, messageKey);
    } catch (err) {
      setError(err.message);
      appendMessage({
        key: `agent-error-${Date.now()}`,
        role: 'agent',
        content: `I could not complete that request: ${err.message}`,
      });
      setAgentBusy(false);
    }
  }

  function connectAgentRun(runId, messageKey) {
    agentEventSourceRef.current?.close();
    const source = new EventSource(buildAgentRunEventsUrl(runId));
    agentEventSourceRef.current = source;
    source.onmessage = (messageEvent) => {
      const event = JSON.parse(messageEvent.data || '{}');
      if (event.type === 'response_delta') {
        updateMessage(messageKey, (message) => ({
          ...message,
          content: event.payload?.text || message.content,
        }));
        return;
      }
      if (event.type === 'response_completed') {
        const response = event.payload?.result || {};
        updateMessage(messageKey, (message) => ({
          ...message,
          content: response.reply || message.content,
          action: isReportWorkflowAction(response.action) ? 'start_workflow' : undefined,
          streaming: false,
        }));
        source.close();
        if (agentEventSourceRef.current === source) agentEventSourceRef.current = null;
        setAgentBusy(false);
        return;
      }
      if (event.type === 'run_failed') {
        updateMessage(messageKey, (message) => ({
          ...message,
          content: `Agent run failed: ${event.payload?.message || 'unknown error'}`,
          streaming: false,
        }));
        source.close();
        if (agentEventSourceRef.current === source) agentEventSourceRef.current = null;
        setAgentBusy(false);
        return;
      }
      if (event.type === 'video_processing_completed') {
        const reportInputs = event.payload?.report_input_files || [];
        if (reportInputs.length) setStagedFiles(reportInputs);
      }
      updateMessage(messageKey, (message) => ({
        ...message,
        agentEvents: appendUniqueAgentEvent(message.agentEvents || [], event),
      }));
    };
    source.onerror = async () => {
      try {
        const run = await getAgentRun(runId);
        if (run.status === 'completed' && run.result) {
          updateMessage(messageKey, (message) => ({
            ...message,
            content: run.result.reply || message.content,
            action: isReportWorkflowAction(run.result.action) ? 'start_workflow' : undefined,
            streaming: false,
          }));
          source.close();
          setAgentBusy(false);
        } else if (run.status === 'failed') {
          throw new Error(run.error?.message || 'Agent run failed');
        }
      } catch (err) {
        source.close();
        setError(err.message);
        updateMessage(messageKey, (message) => ({ ...message, streaming: false }));
        setAgentBusy(false);
      }
    };
  }

  const reportData = useMemo(() => {
    if (result?.report_data) return result.report_data;
    if (!result?.report_final) return null;
    return {
      case_id: result.case_id,
      job_id: result.job_id,
      session_id: result.session_id,
      workflow_type: 'report',
      report_template_profile: result.report_template_profile || reportTemplateProfile,
      summary: {
        workflow_type: 'report',
        status: result.status,
        warnings_count: result.warnings_count || 0,
        tool_result_keys: result.tool_result_keys || [],
        report_template_profile: result.report_template_profile || reportTemplateProfile,
      },
      report: result.report_final,
      report_final: result.report_final,
      warnings: result.warnings || [],
      evidence_trace: result.evidence_trace || [],
      input_images: [],
      image_infos: {},
      execution_plan: {},
      tool_results: {},
      spacing_results: [],
      segment_results: [],
      classification_results: [],
      nkl_results: [],
      gland_caption: {},
      gland_measure_result: {},
      fusion_result: {},
      report_generation_debug: {},
    };
  }, [result, reportTemplateProfile]);
  const canApprove = job?.pending_human_action === 'confirm_plan';
  const planApproved = Boolean(latestEvent(events, 'execute') || ['running', 'finalized'].includes(job?.status));
  const imageCount = stagedFiles.length || job?.input_count || 0;
  const hasWorkflowInput = stagedFiles.some((file) => file.image_valid === true) || Boolean(job?.input_count);

  return (
    <div className={`workspace-app ${sidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
      <WorkspaceSidebar
        activeWorkspace={activeWorkspace}
        collapsed={sidebarCollapsed}
        onCollapse={() => setSidebarCollapsed((value) => !value)}
        onNavigate={setActiveWorkspace}
        reportReady={Boolean(reportData)}
        profileCount={reportTemplateProfiles.length}
      />

      <div className="workspace-content">
        {activeWorkspace === 'chat' && (
          <main className="chat-layout workspace-page">
            <header className="chat-header">
              <div className="chat-header-brand">
                <div>
                  <h1 className="chat-brand-title">Agent Chat</h1>
                  <div className="chat-brand-sub">Context-aware thyroid ultrasound analysis and report workflow</div>
                </div>
              </div>
              <div className="header-status">
                <label className="session-picker">
                  <small>Session</small>
                  <select value={sessionId} onChange={(event) => switchSession(event.target.value)}>
                    {knownSessions.map((item) => (
                      <option value={item} key={item}>{formatSessionLabel(item)}</option>
                    ))}
                  </select>
                </label>
                <button className="new-session-btn" title="Start a new conversation session" onClick={startNewSession}>
                  <MessageSquarePlus size={15} />
                  New Session
                </button>
                <span>{job?.status || (health?.status === 'ok' ? 'Ready' : 'Checking')}</span>
                <button
                  className="header-theme-toggle"
                  title={`Switch to ${theme === 'light' ? 'dark' : 'light'} appearance`}
                  aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} appearance`}
                  onClick={() => setTheme((value) => (value === 'light' ? 'dark' : 'light'))}
                >
                  {theme === 'light' ? <Moon size={17} /> : <Sun size={17} />}
                </button>
              </div>
            </header>

            {error && <div className="alert">{error}</div>}

            <section className="chat-shell">
              <section className="chat-main">
                <div className="conversation-panel-header">
                  <div>
                    <span>Case session · {caseId}</span>
                    <h2>Thyroid ultrasound analysis</h2>
                  </div>
                  <em className={health?.status === 'ok' ? 'online' : ''}>Backend {health?.status || 'checking'}</em>
                </div>
                <div className="chat-thread" ref={chatThreadRef}>
                  {chatMessages.map((message) => (
                    <React.Fragment key={message.key}>
                      <ChatMessage
                        message={message}
                        busy={busy}
                        canApprove={canApprove}
                        planApproved={planApproved}
                        hasReport={Boolean(reportData)}
                        onApprove={approve}
                        onEnterReview={() => setActiveWorkspace('review')}
                        onStartWorkflow={submitJob}
                        hasWorkflowInput={hasWorkflowInput}
                      />
                      {message.key === `${job?.job_id}-received` && (
                        <AgentPlanningTranscript events={events} planApproved={planApproved} />
                      )}
                      {message.key === `${job?.job_id}-running` && (
                        <AgentExecutionTranscript events={events} job={job} reportData={reportData} />
                      )}
                    </React.Fragment>
                  ))}
                </div>

                <div className="chat-input-area">
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept="image/*,video/*,.mp4,.avi,.mov,.mkv,.webm,.m4v"
                    className="hidden-input"
                    onChange={(event) => selectFiles(event.target.files)}
                  />
                  <button
                    className="icon-btn attach-btn"
                    title={stagedFiles.length ? `Attach media · ${stagedFiles.length} currently selected` : 'Attach ultrasound images or video'}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <ImagePlus size={18} />
                    {stagedFiles.length > 0 && <span className="attachment-count">{stagedFiles.length}</span>}
                  </button>
                  <textarea
                    value={prompt}
                    onChange={(event) => setPrompt(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !event.shiftKey) {
                        event.preventDefault();
                        sendText();
                      }
                    }}
                    placeholder="Ask about the current files, case, report, or evidence..."
                  />
                  <button className="icon-btn send-btn" title="Send message" disabled={agentBusy || stagingBusy || (!prompt.trim() && !hasWorkflowInput)} onClick={sendText}>
                    {agentBusy || stagingBusy ? <Loader2 size={18} className="spin" /> : <Send size={18} />}
                  </button>
                </div>
              </section>

              <aside className="activity-panel">
                <section className="case-context-card">
                  <div className="context-card-heading">
                    <h2>Case context</h2>
                    <span>{imageCount} inputs</span>
                  </div>
                  <label className="case-id-field">
                    <span>Case ID</span>
                    <input value={caseId} onChange={(event) => setCaseId(event.target.value)} />
                  </label>
                  <label className="report-profile-select">
                    <span>Report template</span>
                    <select
                      value={reportTemplateProfile}
                      disabled={Boolean(job && !['failed', 'finalized'].includes(job.status))}
                      onChange={(event) => setReportTemplateProfile(event.target.value)}
                    >
                      {reportTemplateProfiles.filter((profile) => profile.installed).map((profile) => (
                        <option value={profile.name} key={profile.name}>{profile.label} · {profile.center_scope}</option>
                      ))}
                    </select>
                  </label>
                </section>

                <div className="activity-card">
                  <div className="activity-card-heading">
                    <h2><UploadCloud size={17} /> Workflow activity</h2>
                    <span>{events.length ? `${events.length} events` : 'Available'}</span>
                  </div>
                  <ol className="event-list">
                    {events.map((event, index) => (
                      <li key={`${event.timestamp}-${index}`}>
                        <span>{event.stage}</span>
                        <p>{event.message}</p>
                        <time>{new Date(event.timestamp).toLocaleTimeString()}</time>
                      </li>
                    ))}
                    {events.length === 0 && (
                      <>
                        <li className="activity-summary-item done">
                          <CircleCheck size={15} />
                          <div><strong>Case created</strong><p>Context and template profile are ready</p></div>
                        </li>
                        <li className="activity-summary-item">
                          <Circle size={15} />
                          <div><strong>Awaiting imaging</strong><p>Preprocessing starts after upload</p></div>
                        </li>
                        <li className="activity-summary-item">
                          <Circle size={15} />
                          <div><strong>Report pending</strong><p>Unlocked after evidence review</p></div>
                        </li>
                      </>
                    )}
                  </ol>
                </div>

                {reportData && (
                  <div className="activity-card compact-report">
                    <h2><FileText size={17} /> Report Output</h2>
                    <pre>{result.report_final}</pre>
                    <button onClick={() => setActiveWorkspace('review')}>
                      <FileText size={16} />
                      Open Review Dashboard
                    </button>
                  </div>
                )}
              </aside>
            </section>
          </main>
        )}

        {activeWorkspace === 'review' && (
          <ReviewDashboard
            reportData={reportData}
            job={job}
            imageCount={imageCount}
            activeHighlight={activeHighlight}
            onHighlightHover={setActiveHighlight}
            onBackToChat={() => setActiveWorkspace('chat')}
          />
        )}

        {activeWorkspace === 'database' && <OpenThyroidDBPage />}

        {activeWorkspace === 'templates' && (
          <TemplateBanksPage
            profiles={reportTemplateProfiles}
            selectedProfile={reportTemplateProfile}
            onSelect={setReportTemplateProfile}
            onProfilesChanged={() => getReportTemplateProfiles()
              .then((payload) => setReportTemplateProfiles(payload.profiles || []))
              .catch((err) => setError(err.message))}
          />
        )}
      </div>
    </div>
  );
}

function WorkspaceSidebar({ activeWorkspace, collapsed, onCollapse, onNavigate, reportReady, profileCount }) {
  const items = [
    { key: 'chat', label: 'Agent Chat', icon: MessageSquareText },
    { key: 'review', label: 'Review Dashboard', icon: ClipboardCheck, badge: reportReady ? 'Ready' : null },
    { key: 'database', label: 'OpenThyroidDB', icon: Database, badge: 'Preview' },
    { key: 'templates', label: 'Template Banks', icon: LayoutTemplate, badge: String(profileCount || 2) },
  ];
  return (
    <aside className="workspace-sidebar">
      <div className="sidebar-brand">
        <div className="sidebar-mark">T</div>
        {!collapsed && (
          <div>
            <strong>ThyroidX</strong>
            <span>Clinical AI Workspace</span>
          </div>
        )}
        <button
          className="sidebar-collapse-btn"
          title={collapsed ? 'Expand navigation' : 'Collapse navigation'}
          onClick={onCollapse}
        >
          {collapsed ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
        </button>
      </div>

      <nav className="workspace-nav" aria-label="Workspace navigation">
        {items.map((item) => {
          const Icon = item.icon;
          return (
            <button
              className={activeWorkspace === item.key ? 'active' : ''}
              key={item.key}
              title={collapsed ? item.label : undefined}
              onClick={() => onNavigate(item.key)}
            >
              <Icon size={19} />
              {!collapsed && <span>{item.label}</span>}
              {!collapsed && item.badge && <em>{item.badge}</em>}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-foot">
        <ShieldCheck size={18} />
        {!collapsed && (
          <div>
            <strong>Evidence first</strong>
            <span>Clinician verification required</span>
          </div>
        )}
      </div>
    </aside>
  );
}

function ReviewDashboard({ reportData, job, imageCount, activeHighlight, onHighlightHover, onBackToChat }) {
  const review = useSafetyReview(reportData);
  if (!reportData) {
    return (
      <main className="review-layout workspace-page">
        <header className="chat-header workspace-section-header">
          <div className="chat-header-brand">
            <div className="chat-logo"><ClipboardCheck size={20} /></div>
            <div>
              <h1 className="chat-brand-title">Review Dashboard</h1>
              <div className="chat-brand-sub">Clinician review, correction, and evidence traceability</div>
            </div>
          </div>
        </header>
        <section className="workspace-empty-state">
          <div className="empty-state-icon"><FileText size={32} /></div>
          <h2>No finalized report yet</h2>
          <p>Complete a report workflow in Agent Chat to open the report, editable findings, and supporting tool evidence here.</p>
          <button onClick={onBackToChat}>
            <ArrowLeft size={16} />
            Go to Agent Chat
          </button>
        </section>
      </main>
    );
  }

  return (
    <main className="review-layout workspace-page">
      <header className="chat-header workspace-section-header">
        <div className="chat-header-brand">
          <div className="chat-logo"><ClipboardCheck size={20} /></div>
          <div>
            <h1 className="chat-brand-title">Review Dashboard</h1>
            <div className="chat-brand-sub">Report editing with source-linked diagnostic evidence</div>
          </div>
        </div>
        <button className="ghost-btn" onClick={onBackToChat}>
          <ArrowLeft size={16} />
          Agent Chat
        </button>
      </header>

      <section className="workflow-summary">
        <div><span>Case</span><strong>{reportData.case_id}</strong></div>
        <div><span>Status</span><strong>{job?.status || reportData.summary?.status}</strong></div>
        <div><span>Images</span><strong>{Object.keys(reportData.image_infos || {}).length || imageCount}</strong></div>
        <div><span>Tool calls</span><strong>{reportData.summary?.tool_result_keys?.length || 0}</strong></div>
        <div><span>Template</span><strong>{reportData.report_template_profile || reportData.summary?.report_template_profile || 'default'}</strong></div>
      </section>

      <section className="review-panels">
        <div className="review-left">
          <ReportViewer reportData={reportData} onHighlightHover={onHighlightHover} review={review} />
        </div>
        <div className="review-right">
          <EvidencePanel reportData={reportData} activeHighlight={activeHighlight} review={review} />
        </div>
      </section>
    </main>
  );
}

const DATABASE_ROWS = [
  { id: 'OTD-000184', modality: 'B-mode', task: 'Segmentation', source: 'Internal', review: 'Expert verified', quality: 98, updated: '2026-07-10' },
  { id: 'OTD-000183', modality: 'CDFI', task: 'TI-RADS features', source: 'Internal', review: 'Corrected', quality: 94, updated: '2026-07-10' },
  { id: 'OTD-000182', modality: 'Video', task: 'Report generation', source: 'TNVideo', review: 'Expert verified', quality: 96, updated: '2026-07-09' },
  { id: 'OTD-000181', modality: 'B-mode', task: 'Classification', source: 'ZJH-2K', review: 'Pending review', quality: 82, updated: '2026-07-09' },
  { id: 'OTD-000180', modality: 'Report', task: 'Structured reporting', source: 'KMVE', review: 'Corrected', quality: 92, updated: '2026-07-08' },
];

function CorpusImportPanel({ onClose, onProfilesChanged }) {
  const [file, setFile] = useState(null);
  const fileInput = useRef(null);
  const [name, setName] = useState('');
  const [label, setLabel] = useState('');
  const [job, setJob] = useState(null);
  const [error, setError] = useState('');
  const [settings, setSettings] = useState(null);
  const running = job && (job.state === 'queued' || job.state === 'running');
  const keyMissing = settings && !settings.api_key_configured;

  useEffect(() => {
    getCorpusImportSettings().then(setSettings).catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!running) return undefined;
    const timer = window.setInterval(() => {
      getCorpusImportStatus(job.job_id)
        .then((next) => {
          setJob(next);
          if (next.state === 'succeeded') onProfilesChanged();
        })
        .catch((err) => setError(err.message));
    }, 3000);
    return () => window.clearInterval(timer);
  }, [running, job?.job_id]);

  const start = () => {
    setError('');
    importReportCorpus({ file, name: name.trim(), label: label.trim() })
      .then(setJob)
      .catch((err) => setError(err.message));
  };

  return (
    <section className="template-import-panel">
      <div className="template-import-head">
        <strong>Import report corpus</strong>
        <span>ver 1</span>
      </div>
      <p>
        Upload de-identified reports as JSONL, JSON or CSV with <code>report_id</code>, <code>findings</code>,
        optional <code>impression</code> and <code>split</code>. Report completeness is calculated with reference to the
        ThyClinScore subscore, which sends each training report to the configured LLM endpoint.
      </p>
      {settings && (
        <p className={`template-import-settings ${keyMissing ? 'missing' : ''}`}>
          Completeness model: {settings.completeness_model} · {settings.endpoint} · API key{' '}
          {keyMissing ? `not configured (set ${settings.api_key_env} on the server)` : 'configured'}
        </p>
      )}
      <div className="template-import-form">
        <div className="template-import-field">
          <span>Corpus file</span>
          {/* the native file control is drawn in the browser's language; use our own button and label instead */}
          <div className="template-import-file">
            <input ref={fileInput} type="file" accept=".jsonl,.json,.csv" hidden disabled={running} onChange={(event) => setFile(event.target.files?.[0] || null)} />
            <button type="button" className="template-import-choose" disabled={running} onClick={() => fileInput.current?.click()}>Choose file</button>
            <span className={file ? '' : 'empty'}>{file ? file.name : 'No file chosen'}</span>
          </div>
        </div>
        <label>
          <span>Profile name</span>
          <input type="text" value={name} placeholder="hospital_a" disabled={running} onChange={(event) => setName(event.target.value)} />
        </label>
        <label>
          <span>Label</span>
          <input type="text" value={label} placeholder="Hospital A" disabled={running} onChange={(event) => setLabel(event.target.value)} />
        </label>
      </div>
      <div className="template-import-actions">
        <button className="template-import-start" disabled={!file || !name.trim() || running || keyMissing} onClick={start}>
          {running ? <Loader2 size={14} className="spin" /> : <UploadCloud size={14} />}
          {running ? 'Building' : 'Build profile'}
        </button>
        <button className="template-import-close" disabled={running} onClick={onClose}>Close</button>
      </div>
      {job && (
        <div className={`template-import-status ${job.state}`}>
          <div>
            {job.state === 'succeeded' ? <CheckCircle2 size={14} /> : running ? <Loader2 size={14} className="spin" /> : <Circle size={14} />}
            <strong>{job.name}</strong>
            <span>{job.state}{job.stage ? ` · ${job.stage}` : ''}</span>
          </div>
          {running && <progress max="1" value={job.progress || 0} />}
          {job.message && <p>{job.message}</p>}
          {job.state === 'succeeded' && job.result && (
            <p>
              {job.result.selected} reports selected; templates: {Object.entries(job.result.templates || {}).map(([key, value]) => `${key} ${value}`).join(', ')}.
            </p>
          )}
          {job.state === 'succeeded' && job.result?.warnings?.length > 0 && <p>Warnings: {job.result.warnings.join('; ')}</p>}
        </div>
      )}
      {error && <div className="template-import-status failed"><p>{error}</p></div>}
    </section>
  );
}

function TemplateBanksPage({ profiles, selectedProfile, onSelect, onProfilesChanged }) {
  const [importOpen, setImportOpen] = useState(false);
  return (
    <main className="template-layout workspace-page">
      <header className="chat-header workspace-section-header">
        <div className="chat-header-brand">
          <div className="chat-logo"><LayoutTemplate size={20} /></div>
          <div>
            <h1 className="chat-brand-title">Template Banks</h1>
            <div className="chat-brand-sub">Select a center-specific phase-to-report generation profile</div>
          </div>
        </div>
        <button className="ghost-btn" onClick={() => setImportOpen(true)} title="Build an experimental profile from your own reports">
          <UploadCloud size={16} />
          Import report corpus
        </button>
      </header>

      {importOpen && <CorpusImportPanel onClose={() => setImportOpen(false)} onProfilesChanged={onProfilesChanged} />}

      <section className="template-intro">
        <div>
          <span>Installed profiles</span>
          <h2>Independent generators behind one report workflow contract</h2>
        </div>
        <p>Profiles share the same structured tool context, but retain their own tokenizer, bank schema, retrieval strategy, placeholders, and report assembly. Selection is fixed when a report case starts.</p>
      </section>

      <section className="template-profile-list">
        {profiles.map((profile) => {
          const selected = selectedProfile === profile.name;
          return (
            <article className={`template-profile-row ${selected ? 'selected' : ''}`} key={profile.name}>
              <div className="template-profile-icon"><LayoutTemplate size={21} /></div>
              <div className="template-profile-copy">
                <div>
                  <strong>{profile.label}</strong>
                  {profile.default && <span>Default</span>}
                  {profile.exact_profile && <span>Exact regression</span>}
                  {profile.experimental && <span className="experimental">Experimental</span>}
                </div>
                <p>{profile.description}</p>
                <dl>
                  <div><dt>Center scope</dt><dd>{profile.center_scope}</dd></div>
                  <div><dt>Output style</dt><dd>{profile.output_style}</dd></div>
                  <div><dt>Assets</dt><dd>{profile.required_files?.length || 0} frozen files</dd></div>
                </dl>
              </div>
              <div className="template-profile-action">
                <span className={profile.installed ? 'installed' : 'missing'}>
                  {profile.installed ? <CheckCircle2 size={14} /> : <Circle size={14} />}
                  {profile.installed ? 'Installed' : 'Unavailable'}
                </span>
                <button disabled={!profile.installed || selected} onClick={() => onSelect(profile.name)}>
                  {selected ? 'Selected' : 'Use profile'}
                </button>
              </div>
            </article>
          );
        })}
      </section>

      <section className="template-builder-roadmap">
        <Brain size={20} />
        <div>
          <strong>Template Builder Skill</strong>
          <p>Imported corpora are built using an SMU-HMC-like template procedure and installed as experimental profiles; the build report lists the templates that were automatically excluded. Before any actual use, please review the generated reports.</p>
        </div>
      </section>
    </main>
  );
}

function OpenThyroidDBPage() {
  const [query, setQuery] = useState('');
  const [reviewFilter, setReviewFilter] = useState('all');
  const rows = DATABASE_ROWS.filter((row) => {
    const matchesQuery = `${row.id} ${row.modality} ${row.task} ${row.source}`.toLowerCase().includes(query.toLowerCase());
    const matchesReview = reviewFilter === 'all' || row.review === reviewFilter;
    return matchesQuery && matchesReview;
  });

  return (
    <main className="database-layout workspace-page">
      <header className="chat-header workspace-section-header">
        <div className="chat-header-brand">
          <div className="chat-logo"><Database size={20} /></div>
          <div>
            <h1 className="chat-brand-title">OpenThyroidDB</h1>
            <div className="chat-brand-sub">Curated thyroid ultrasound data and clinician-refined feedback</div>
          </div>
        </div>
        <span className="prototype-badge">Interface preview</span>
      </header>

      <section className="database-metrics" aria-label="Database overview (sample values)">
        <div><HardDrive size={18} /><span>Curated records (sample)</span><strong>2,247</strong></div>
        <div><Images size={18} /><span>Ultrasound studies (sample)</span><strong>17,108</strong></div>
        <div><ClipboardCheck size={18} /><span>Expert reviewed (sample)</span><strong>81%</strong></div>
        <div><Layers3 size={18} /><span>Task collections (sample)</span><strong>4</strong></div>
      </section>

      <section className="feedback-lifecycle" aria-label="Clinician in the loop lifecycle">
        <div className="lifecycle-copy">
          <span>Clinician-in-the-loop roadmap</span>
          <h2>From traceable Agent outputs to reusable, expert-refined data</h2>
          <p>This preview reserves the product surface for reviewed masks, predictions, reports, and curated feedback. Persistence and model-update automation remain future work.</p>
        </div>
        <div className="lifecycle-steps">
          <div><Bot size={18} /><strong>Agent outputs</strong><span>Masks, predictions, reports</span></div>
          <ChevronRight size={18} />
          <div><ClipboardCheck size={18} /><strong>Clinician review</strong><span>Verify and correct</span></div>
          <ChevronRight size={18} />
          <div><ShieldCheck size={18} /><strong>Curated feedback</strong><span>Auditable refinements</span></div>
          <ChevronRight size={18} />
          <div><Database size={18} /><strong>Evolving dataset</strong><span>Versioned storage</span></div>
        </div>
      </section>

      <section className="database-browser">
        <div className="database-toolbar">
          <div>
            <h2>Curated records</h2>
            <span>Sample data only · no persistence is connected in this phase</span>
          </div>
          <div className="database-controls">
            <label className="database-search">
              <Search size={16} />
              <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search records" />
            </label>
            <label className="database-filter">
              <Filter size={16} />
              <select value={reviewFilter} onChange={(event) => setReviewFilter(event.target.value)}>
                <option value="all">All review states</option>
                <option value="Expert verified">Expert verified</option>
                <option value="Corrected">Corrected</option>
                <option value="Pending review">Pending review</option>
              </select>
            </label>
          </div>
        </div>

        <div className="database-table-wrap">
          <table className="database-table">
            <thead>
              <tr>
                <th>Record</th>
                <th>Modality</th>
                <th>Task</th>
                <th>Source</th>
                <th>Review state</th>
                <th>Quality</th>
                <th>Updated</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id}>
                  <td><Database size={15} /><strong>{row.id}</strong></td>
                  <td><span className="data-chip">{row.modality}</span></td>
                  <td>{row.task}</td>
                  <td>{row.source}</td>
                  <td><span className={`review-state ${row.review.toLowerCase().replaceAll(' ', '-')}`}>{row.review}</span></td>
                  <td><span className="quality-score">{row.quality}%</span></td>
                  <td>{row.updated}</td>
                </tr>
              ))}
              {!rows.length && (
                <tr><td colSpan="7" className="database-empty">No sample records match the current filters.</td></tr>
              )}
            </tbody>
          </table>
        </div>
        <footer className="database-footer">
          <span>Showing {rows.length} of {DATABASE_ROWS.length} preview records</span>
          <div><button title="Previous page" disabled><ChevronLeft size={16} /></button><strong>1</strong><button title="Next page" disabled><ChevronRight size={16} /></button></div>
        </footer>
      </section>
    </main>
  );
}

function AgentPlanningTranscript({ events, planApproved }) {
  const preprocess = latestEvent(events, 'preprocess');
  const plan = latestEvent(events, 'plan');
  const status = planApproved ? 'approved' : plan ? 'awaiting approval' : preprocess ? 'planning' : 'preparing';
  const steps = [
    { key: 'skill', label: 'Loading thyroid-report-generation skill', done: true, active: false },
    { key: 'request', label: 'Analyzing report request', done: true, active: false },
    { key: 'preprocess', label: 'Preprocessing ultrasound images', done: Boolean(preprocess), active: !preprocess },
    { key: 'plan', label: 'Designing diagnostic workflow', done: Boolean(plan), active: Boolean(preprocess && !plan) },
  ];

  return (
    <div className="chat-msg agent workflow-transcript-msg">
      <div className="chat-msg-avatar"><Bot size={16} /></div>
      <div className="chat-msg-body">
        <div className="chat-msg-label agent-label">Agent</div>
        <div className="agent-workflow-card">
          <div className="agent-workflow-header">
            <div>
              <span className="agent-working-kicker">ThyroidXAgent is working</span>
              <strong>Preparing diagnostic plan</strong>
            </div>
            <span className={`workflow-status-pill ${status}`}>{status}</span>
          </div>

          <div className="skill-load-card">
            <Bot size={15} />
            <div>
              <strong>Skill selected</strong>
              <span>thyroid-report-generation · Workflow MCP/API contract · evidence required</span>
            </div>
          </div>

          <div className="agent-step-list">
            {steps.map((step) => (
              <div className={`agent-step ${step.done ? 'done' : ''} ${step.active ? 'active' : ''}`} key={step.key}>
                {step.done ? <CircleCheck size={16} /> : step.active ? <Loader2 size={16} className="spin" /> : <Circle size={16} />}
                <span>{step.label}</span>
              </div>
            ))}
          </div>

          {preprocess && <PreprocessCard event={preprocess} />}
          {plan && <PlanCard event={plan} />}
        </div>
      </div>
    </div>
  );
}

function AgentExecutionTranscript({ events, job, reportData }) {
  const plan = latestEvent(events, 'plan');
  const execute = latestEvent(events, 'execute');
  const toolEvents = events.filter((event) => event.stage === 'tool');
  const evidence = latestEvent(events, 'evidence');
  const report = latestEvent(events, 'report');
  const status = reportData || report ? 'finalized' : job?.status || 'running';
  const steps = [
    { key: 'approved', label: 'Diagnostic plan approved', done: true, active: false },
    { key: 'execute', label: 'Executing GPU diagnostic tools', done: Boolean(evidence || report), active: Boolean(!evidence && !report) },
    { key: 'evidence', label: 'Collecting structured evidence', done: Boolean(evidence), active: Boolean(toolEvents.length > 0 && !evidence) },
    { key: 'report', label: 'Generating reviewable report', done: Boolean(reportData || report), active: Boolean(evidence && !reportData && !report) },
  ];

  return (
    <div className="chat-msg agent workflow-transcript-msg execution-transcript-msg">
      <div className="chat-msg-avatar"><Bot size={16} /></div>
      <div className="chat-msg-body">
        <div className="chat-msg-label agent-label">Agent</div>
        <div className="agent-workflow-card">
          <div className="agent-workflow-header">
            <div>
              <span className="agent-working-kicker">Executing approved workflow</span>
              <strong>GPU tools and evidence collection</strong>
            </div>
            <span className={`workflow-status-pill ${status}`}>{status}</span>
          </div>

          <div className="agent-step-list">
            {steps.map((step) => (
              <div className={`agent-step ${step.done ? 'done' : ''} ${step.active ? 'active' : ''}`} key={step.key}>
                {step.done ? <CircleCheck size={16} /> : step.active ? <Loader2 size={16} className="spin" /> : <Circle size={16} />}
                <span>{step.label}</span>
              </div>
            ))}
          </div>

          <ExecutionCard event={execute || plan} toolEvents={toolEvents} />
          {toolEvents.length > 0 && <ToolResultsCard events={toolEvents} />}
          {evidence && <EvidenceSummaryCard event={evidence} />}
        </div>
      </div>
    </div>
  );
}

function PreprocessCard({ event, title = 'Preprocessing output' }) {
  const imageInfos = Object.values(event.payload?.image_infos || {});
  const summary = event.payload?.summary || {};
  return (
    <section className="agent-artifact-card">
      <div className="artifact-title">
        <Images size={16} />
        <span>{title}</span>
      </div>
      <div className="artifact-metrics">
        <span>{summary.image_count || imageInfos.length} images</span>
        <span>{summary.nodule_candidate_count || 0} nodule candidates</span>
        {typeof summary.cdfi_image_count === 'number' && <span>{summary.cdfi_image_count} CDFI</span>}
        <span>{(summary.regions || []).join(', ') || 'regions pending'}</span>
      </div>
      <div className="artifact-image-grid">
        {imageInfos.slice(0, 8).map((image, index) => (
          <div className="artifact-image-card" key={image.image_id || `${image.path}-${index}`}>
            <img src={buildStaticImageUrl(image.path || image.original_path)} alt={image.region || image.image_id} />
            <div>
              <strong>{image.image_id || `image_${index + 1}`}</strong>
              <span>{image.region || '-'} · {(image.modal || 'b-mode').toUpperCase()}</span>
              <em>{image.has_nodule ? 'Nodule candidate' : 'ROI crop'}</em>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function PlanCard({ event }) {
  const plan = event.payload?.diagnostic_plan || {};
  const stages = plan.stages || [];
  return (
    <section className="agent-artifact-card">
      <div className="artifact-title">
        <Brain size={16} />
        <span>Workflow designed</span>
      </div>
      <div className="workflow-plan-card">
        {stages.map((stage, index) => (
          <div className="workflow-stage" key={stage.stage_id || index}>
            <div className="workflow-stage-dot" />
            <div className="workflow-stage-body">
              <strong>Stage {stage.stage_id || index + 1}: {stage.stage_name || 'Diagnostic stage'}</strong>
              {(stage.tasks || []).map((task, taskIndex) => (
                <div className="workflow-task" key={`${task.tool}-${taskIndex}`}>
                  <code>{task.tool || '-'}</code>
                  <span>{task.description || '-'}</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function ExecutionCard({ event, toolEvents }) {
  const tools = event?.payload?.summary?.tools || [];
  const completed = completedToolNames(toolEvents);
  return (
    <section className="agent-artifact-card">
      <div className="artifact-title">
        <Wrench size={16} />
        <span>Tool execution</span>
      </div>
      <div className="tool-chip-row">
        {tools.map((tool) => (
          <span className={completed.has(tool) ? 'tool-chip done' : 'tool-chip'} key={tool}>
            {completed.has(tool) ? <CircleCheck size={13} /> : <Loader2 size={13} className="spin" />}
            {tool}
          </span>
        ))}
      </div>
    </section>
  );
}

function ToolResultsCard({ events }) {
  return (
    <section className="agent-artifact-card">
      <div className="artifact-title">
        <Wrench size={16} />
        <span>Tool outputs</span>
      </div>
      <div className="tool-result-list">
        {events.map((event) => {
          const summary = event.payload?.summary || {};
          return (
            <div className="tool-result-row" key={`${event.timestamp}-${event.payload?.tool_name}`}>
              <code>{event.payload?.tool_name}</code>
              <span>{formatToolSummary(summary)}</span>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function EvidenceSummaryCard({ event }) {
  const keys = event.payload?.tool_result_keys || [];
  return (
    <section className="agent-artifact-card">
      <div className="artifact-title">
        <FileText size={16} />
        <span>Evidence collected</span>
      </div>
      <div className="evidence-key-row">
        {keys.map((key) => <code key={key}>{key}</code>)}
      </div>
    </section>
  );
}

function latestEvent(events, stage) {
  return [...events].reverse().find((event) => event.stage === stage);
}

function completedToolNames(toolEvents) {
  const aliases = {
    image_infos: ['preprocess'],
    spacing_results: ['spacing_predict'],
    gland_measure_result: ['gland_measure'],
    segment_results: ['nodule_segment'],
    classification_results: ['tirads_classifier'],
    fusion_result: ['nodule_fusion'],
    nkl_results: ['nkl_detector'],
    nodule_detected_images: ['nodule_segment'],
  };
  const names = new Set();
  toolEvents.forEach((event) => {
    const name = event.payload?.tool_name;
    if (!name) return;
    names.add(name);
    (aliases[name] || []).forEach((alias) => names.add(alias));
  });
  return names;
}

function formatToolSummary(summary) {
  if (summary.caption) return summary.caption;
  if (summary.measurement_text) return summary.measurement_text;
  if (typeof summary.fused_nodule_count === 'number') return `${summary.fused_nodule_count} fused nodules`;
  if (typeof summary.count === 'number') return `${summary.count} results${summary.success_count ? `, ${summary.success_count} successful` : ''}`;
  if (typeof summary.image_count === 'number') return `${summary.image_count} images, ${summary.nodule_candidate_count || 0} nodule candidates`;
  if (summary.keys?.length) return `keys: ${summary.keys.join(', ')}`;
  return summary.kind || 'completed';
}

function ChatMessage({ message, busy, canApprove, planApproved, hasReport, onApprove, onEnterReview, onStartWorkflow, hasWorkflowInput }) {
  const isAgent = message.role === 'agent';
  const perception = [...(message.agentEvents || [])].reverse().find((event) => event.type === 'perception_completed');
  const noduleAnalysis = [...(message.agentEvents || [])].reverse().find((event) => event.type === 'nodule_analysis_completed');
  const videoFrames = [...(message.agentEvents || [])].reverse().find((event) => event.type === 'video_processing_completed');
  return (
    <div className={`chat-msg ${isAgent ? 'agent' : 'user'}`}>
      <div className="chat-msg-avatar">{isAgent ? <Bot size={16} /> : <User size={16} />}</div>
      <div className="chat-msg-body">
        <div className={`chat-msg-label ${isAgent ? 'agent-label' : 'user-label'}`}>{isAgent ? 'Agent' : 'You'}</div>
        <div className={`chat-msg-content ${isAgent ? 'agent-msg' : 'user-msg'}`}>
          <p className={message.streaming ? 'streaming-response' : ''}>
            {message.streaming && <Loader2 size={14} className="spin" />}
            <span>{message.content}</span>
          </p>
          {message.agentEvents?.length > 0 && <AgentActionTrace events={message.agentEvents} />}
          {perception?.payload?.success && <PreprocessCard event={perception} title="L1 image perception" />}
          {noduleAnalysis?.payload?.success && <NoduleAnalysisCard event={noduleAnalysis} />}
          {videoFrames?.payload?.success && <VideoKeyframeCard event={videoFrames} />}
          {message.attachments?.length > 0 && (
            <div className="message-attachments">
              {message.attachments.map((item, index) => (
                <div className="message-thumb" key={`${message.key}-${item.fileId || item.path || index}`}>
                  {item.mediaType === 'video' ? (
                    <video src={buildStaticImageUrl(item.path)} controls preload="metadata" />
                  ) : (
                    <img src={buildStaticImageUrl(item.path)} alt={item.name} />
                  )}
                  <span title={item.originalName || item.name}>{item.name}</span>
                </div>
              ))}
            </div>
          )}
          {message.action === 'approve_plan' && (
            planApproved ? (
              <span className="approval-complete"><CircleCheck size={15} /> Plan approved</span>
            ) : (
              <button disabled={busy || !canApprove} onClick={onApprove}>
                <ShieldCheck size={16} />
                Approve Plan
              </button>
            )
          )}
          {message.action === 'enter_review' && (
            <div className="review-ready-card">
              <div>
                <CheckCircle2 size={17} />
                <span>Workflow output is ready for manual review.</span>
              </div>
              <button disabled={!hasReport} onClick={onEnterReview}>
                <FileText size={16} />
                Enter Review Mode
              </button>
            </div>
          )}
          {message.action === 'start_workflow' && (
            <div className="workflow-offer-card">
              <div>
                <Play size={17} />
                <span>Run the constrained report skill with plan approval and evidence tracking.</span>
              </div>
              <button disabled={busy || !hasWorkflowInput} onClick={onStartWorkflow}>
                <Play size={16} />
                Start Report Workflow
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function AgentActionTrace({ events }) {
  const visible = events.filter((event) => [
    'run_queued',
    'run_started',
    'context_loaded',
    'action_selected',
    'perception_started',
    'perception_cache_hit',
    'perception_failed',
    'nodule_analysis_started',
    'nodule_candidates_resolved',
    'nodule_tools_started',
    'nodule_analysis_cache_hit',
    'nodule_analysis_failed',
    'video_processing_started',
    'video_processing_cache_hit',
    'video_processing_failed',
    'action_completed',
    'response_generated',
  ].includes(event.type));
  if (!visible.length) return null;
  return (
    <div className="agent-action-trace">
      {visible.map((event, index) => (
        <div className="agent-action-row" key={`${event.type}-${event.timestamp || index}`}>
          {event.type === 'action_selected' ? <Brain size={14} /> : <CircleCheck size={14} />}
          <div>
            <strong>{formatAgentEventType(event.type)}</strong>
            <span>{event.summary}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

function formatAgentEventType(type) {
  if (type === 'run_queued') return 'Run queued';
  if (type === 'run_started') return 'Run started';
  if (type === 'context_loaded') return 'Context read';
  if (type === 'action_selected') return 'Action selected';
  if (type === 'perception_started') return 'Image perception started';
  if (type === 'perception_cache_hit') return 'Perception cache reused';
  if (type === 'perception_failed') return 'Image perception failed';
  if (type === 'nodule_analysis_started') return 'Nodule analysis started';
  if (type === 'nodule_candidates_resolved') return 'Candidate resolved';
  if (type === 'nodule_tools_started') return 'Diagnostic tools started';
  if (type === 'nodule_analysis_cache_hit') return 'Nodule analysis reused';
  if (type === 'nodule_analysis_failed') return 'Nodule analysis failed';
  if (type === 'video_processing_started') return 'Video analysis started';
  if (type === 'video_processing_cache_hit') return 'Video keyframes reused';
  if (type === 'video_processing_failed') return 'Video analysis failed';
  if (type === 'response_generated') return 'Response prepared';
  return 'Action completed';
}

function appendUniqueAgentEvent(events, event) {
  if (events.some((item) => item.sequence === event.sequence && item.run_id === event.run_id)) return events;
  return [...events, event];
}

function appendUniqueJobEvent(events, event) {
  if (events.some((item) => item.sequence === event.sequence)) return events;
  return [...events, event].sort((left, right) => (left.sequence || 0) - (right.sequence || 0));
}

function toMessageAttachment(file) {
  return {
    fileId: file.file_id,
    name: file.name,
    originalName: file.original_name || file.upload_name,
    path: file.stored_path,
    mediaType: file.media_type,
  };
}

function formatUploadMessage(files) {
  const duplicates = files.filter((file) => file.deduplicated).length;
  const renamed = files.filter((file) => (
    !file.deduplicated && file.original_name && file.original_name !== file.name
  ));
  const videoCount = files.filter((file) => file.media_type === 'video').length;
  const imageCount = files.length - videoCount;
  const media = [];
  if (imageCount) media.push(`${imageCount} image${imageCount > 1 ? 's' : ''}`);
  if (videoCount) media.push(`${videoCount} video${videoCount > 1 ? 's' : ''}`);
  const parts = [`Selected ${media.join(' and ')} for the current thyroid ultrasound session.`];
  if (duplicates) parts.push(`${duplicates} previously staged file${duplicates > 1 ? 's were' : ' was'} reused.`);
  if (renamed.length) {
    parts.push(`${renamed.length} same-name file${renamed.length > 1 ? 's were' : ' was'} renamed to avoid ambiguity.`);
  }
  return parts.join(' ');
}

function VideoKeyframeCard({ event }) {
  const summary = event.payload?.summary || {};
  const frames = event.payload?.selected_frames || [];
  return (
    <section className="agent-artifact-card video-keyframe-card">
      <div className="artifact-title">
        <Video size={16} />
        <span>Video keyframes prepared</span>
      </div>
      <div className="artifact-metrics">
        <span>{summary.video_count || 0} videos</span>
        <span>{summary.sampled_frame_count || 0} sampled</span>
        <span>{summary.selected_frame_count || frames.length} selected</span>
        <span>{(summary.regions || []).join(', ') || 'regions pending'}</span>
      </div>
      <div className="artifact-image-grid">
        {frames.slice(0, 12).map((frame, index) => {
          const staged = frame.staged_file || {};
          return (
            <div className="artifact-image-card" key={`${frame.source_file_id}-${frame.frame_index}-${index}`}>
              <img src={buildStaticImageUrl(staged.stored_path || frame.path)} alt={staged.name || frame.name} />
              <div>
                <strong>{staged.name || frame.name}</strong>
                <span>{frame.region_code || '-'} · frame {frame.frame_index}</span>
                <em>{Math.round((frame.confidence || 0) * 100)}% confidence</em>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function NoduleAnalysisCard({ event }) {
  const summary = event.payload?.summary || {};
  const analyses = event.payload?.analyses || [];
  return (
    <section className="agent-artifact-card nodule-analysis-card">
      <div className="artifact-title">
        <Activity size={16} />
        <span>L2 nodule characterization</span>
      </div>
      <div className="artifact-metrics">
        <span>{summary.analyzed_count || analyses.length} analyzed</span>
        <span>{summary.detected_count || 0} segmented</span>
        <span>{summary.classified_count || 0} characterized</span>
      </div>
      <div className="nodule-analysis-list">
        {analyses.map((analysis) => (
          <article className="nodule-analysis-item" key={analysis.image_id}>
            <div className="nodule-analysis-heading">
              <strong>{analysis.image_id}</strong>
              <span>{analysis.region || '-'} · {(analysis.modal || 'b-mode').toUpperCase()}</span>
              {analysis.tirads_level != null && <em>TI-RADS {analysis.tirads_level}</em>}
            </div>
            {!analysis.nodule_detected ? (
              <p>Segmentation did not confirm a valid nodule region.</p>
            ) : (
              <>
                <div className="nodule-feature-grid">
                  {Object.entries(analysis.features || {}).map(([name, feature]) => (
                    <div key={name}>
                      <span>{formatNoduleFeatureName(name)}</span>
                      <strong>{feature.class_name_cn || feature.class_name || '-'}</strong>
                      {feature.confidence != null && <em>{Math.round(feature.confidence * 100)}%</em>}
                    </div>
                  ))}
                </div>
                <div className="nodule-analysis-footer">
                  {analysis.size_mm?.width != null && analysis.size_mm?.height != null && (
                    <span>Mask extent {analysis.size_mm.width} × {analysis.size_mm.height} mm</span>
                  )}
                  {analysis.diagnosis_label && <span>Initial class {analysis.diagnosis_label}</span>}
                  {analysis.probability_malignant != null && (
                    <span>Malignancy probability {Math.round(analysis.probability_malignant * 100)}%</span>
                  )}
                </div>
              </>
            )}
          </article>
        ))}
      </div>
    </section>
  );
}

function formatNoduleFeatureName(name) {
  return {
    composition: 'Composition',
    echogenicity: 'Echogenicity',
    echogenic_foci: 'Echogenic foci',
    margin: 'Margin',
    shape: 'Shape',
  }[name] || name;
}

function isReportWorkflowAction(action) {
  return action?.proposed_workflow === 'thyroid-report-generation' || action?.type === 'offer_report_workflow';
}

function restoreSelectedFiles(conversation, allFiles) {
  const events = (conversation.messages || []).flatMap((message) => message.events || []);
  const completed = [...events].reverse().find((event) => event.type === 'video_processing_completed');
  const selected = completed?.payload?.report_input_files || [];
  if (!selected.length) return allFiles;
  const ids = new Set(selected.map((file) => file.file_id).filter(Boolean));
  return allFiles.filter((file) => ids.has(file.file_id));
}

const SESSION_STORAGE_KEY = 'thyroidxagent.online.session-id';
const SESSION_REGISTRY_KEY = 'thyroidxagent.online.sessions';
const THEME_STORAGE_KEY = 'thyroidxagent.online.theme';
const LEGACY_SESSION_STORAGE_KEY = 'thyrgagent.online.session-id';
const LEGACY_SESSION_REGISTRY_KEY = 'thyrgagent.online.sessions';
const LEGACY_THEME_STORAGE_KEY = 'thyrgagent.online.theme';

function readMigratedStorage(key, legacyKey) {
  const current = window.localStorage.getItem(key);
  if (current !== null) return current;
  const legacy = window.localStorage.getItem(legacyKey);
  if (legacy !== null) window.localStorage.setItem(key, legacy);
  return legacy;
}

function getInitialTheme() {
  const stored = readMigratedStorage(THEME_STORAGE_KEY, LEGACY_THEME_STORAGE_KEY);
  return stored === 'dark' ? 'dark' : 'light';
}

function getOrCreateSessionId() {
  const existing = readMigratedStorage(SESSION_STORAGE_KEY, LEGACY_SESSION_STORAGE_KEY);
  if (existing) {
    registerSessionId(existing);
    return existing;
  }
  const value = createSessionId();
  window.localStorage.setItem(SESSION_STORAGE_KEY, value);
  registerSessionId(value);
  return value;
}

function createSessionId() {
  return `online-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
}

function getKnownSessionIds() {
  try {
    const parsed = JSON.parse(readMigratedStorage(SESSION_REGISTRY_KEY, LEGACY_SESSION_REGISTRY_KEY) || '[]');
    return Array.isArray(parsed) ? parsed.filter((item) => typeof item === 'string') : [];
  } catch {
    return [];
  }
}

function registerSessionId(sessionId) {
  const sessions = getKnownSessionIds().filter((item) => item !== sessionId);
  window.localStorage.setItem(SESSION_REGISTRY_KEY, JSON.stringify([sessionId, ...sessions].slice(0, 20)));
}

function formatSessionLabel(sessionId) {
  const parts = sessionId.split('-');
  return `Session ${parts.slice(-2).join('-')}`;
}
