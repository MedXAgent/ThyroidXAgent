import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Edit3, ExternalLink, Pencil, RotateCcw, Save, ShieldCheck, Trash2, X } from 'lucide-react';
import { buildStaticImageUrl } from '../config';
import {
  KEYWORD_TYPE,
  SECTION_HEADING,
  SafetyGuide,
  SafetyKeyframes,
  SafetyText,
  alignSection,
  draftTexts,
  sectionSegments,
  spanSelection,
  unitSelection,
} from './SafetyReview';

function escapeHtml(value) {
  return String(value || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function highlightedHtml(text) {
  return escapeHtml(text)
    .split('\n')
    .map((line) => {
      if (!line.trim()) return '<br />';
      let html = line;
      html = html.replace(
        /(\d+(\.\d+)?×\d+(\.\d+)?(×\d+(\.\d+)?)?mm)/g,
        '<span class="report-highlight highlight-dimension" data-type="dimension" title="Click to edit · Source: gland_measure">$1</span>',
      );
      html = html.replace(
        /(TI-RADS\s*\d(-\d)?级|TI-RADS\d(-\d)?类|TI-RADS\d(-\d)?级|TIRADS\s*\d(-\d)?级)/gi,
        '<span class="report-highlight highlight-level" data-type="level" title="Click to edit · Source: tirads_classifier">$1</span>',
      );
      html = html.replace(
        /(低回声|高回声|无回声|等回声|囊实性|极低回声|低-等回声|混合性)/g,
        '<span class="report-highlight highlight-echo" data-type="echo" title="Click to edit · Source: nodule_segment">$1</span>',
      );
      return `<p>${html}</p>`;
    })
    .join('');
}

const toolSourceMap = {
  dimension: { tool: 'gland_measure + spacing_predict', section: 'basic' },
  level: { tool: 'tirads_classifier', section: 'tirads' },
  echo: { tool: 'nodule_segment', section: 'segment' },
};

const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

// Deleting a whole sentence also removes one adjacent separator (line break in the findings, "；" in the impression).
function deletionRange(text, start, end, section) {
  const separator = section === 'findings' ? '\n' : '；';
  if (text[end] === separator) return [start, end + 1];
  if (start > 0 && text[start - 1] === separator) return [start - 1, end];
  return [start, end];
}

export default function ReportViewer({ reportData, onHighlightHover, review }) {
  const [editMode, setEditMode] = useState(false);
  const [reportText, setReportText] = useState(reportData?.report || reportData?.report_final || '');
  const [editingSpan, setEditingSpan] = useState(null);
  const [editValue, setEditValue] = useState('');
  const [popoverPos, setPopoverPos] = useState(null);
  // Safety view: the draft text, selection and view switch are shared with the evidence panel through `review`.
  const [clause, setClause] = useState(null);
  const [clauseDialog, setClauseDialog] = useState(null);
  const [keyword, setKeyword] = useState(null);
  const [safetyEdit, setSafetyEdit] = useState(null);
  const [notice, setNotice] = useState('');
  const editRef = useRef(null);
  const editInputRef = useRef(null);
  const keywordInputRef = useRef(null);
  const reportBodyRef = useRef(null);
  const safety = review?.safety;
  const safetyReady = Boolean(review?.ready);
  const safetyView = Boolean(review?.active && safetyReady);
  const safetyFrames = safetyView && Object.keys(safety.frames || {}).length > 0;
  const texts = review?.texts;
  const textsChanged = Boolean(
    safetyReady && texts && (texts.findings !== safety.draft.findings || texts.impression !== safety.draft.impression),
  );

  function clearSafetyUi() {
    setClause(null);
    setClauseDialog(null);
    setKeyword(null);
  }

  useEffect(() => {
    setReportText(reportData?.report || reportData?.report_final || '');
    setEditMode(false);
    setEditingSpan(null);
    setPopoverPos(null);
    clearSafetyUi();
    setSafetyEdit(null);
    setNotice('');
  }, [reportData]);

  useEffect(() => {
    if (editingSpan && editInputRef.current) {
      editInputRef.current.focus();
      editInputRef.current.select();
    }
  }, [editingSpan]);

  useEffect(() => {
    if (keyword && keywordInputRef.current) {
      keywordInputRef.current.focus();
      keywordInputRef.current.select();
    }
  }, [keyword?.uid, keyword?.k]);

  const imageList = useMemo(() => {
    const infos = Object.values(reportData?.image_infos || {});
    if (infos.length) return infos;
    return (reportData?.input_images || []).map((path, index) => ({
      image_id: `input_${index + 1}`,
      path,
      original_path: path,
      region: 'input',
    }));
  }, [reportData]);

  function saveEdit() {
    const next = editRef.current?.innerText || reportText;
    setReportText(next);
    setEditMode(false);
    setEditingSpan(null);
    setPopoverPos(null);
  }

  function handleMouseOver(event) {
    const target = event.target.closest?.('.report-highlight');
    if (target) onHighlightHover?.(target.dataset.type);
  }

  function handleMouseOut(event) {
    const target = event.target.closest?.('.report-highlight');
    if (target) onHighlightHover?.(null);
  }

  function handleReportClick(event) {
    if (safetyView) {
      if (!event.target.closest?.('.highlight-popover')) {
        setClause(null);
        setKeyword(null);
      }
      return;
    }
    if (editMode) return;
    const span = event.target.closest?.('.report-highlight');
    if (!span || !reportBodyRef.current) {
      setEditingSpan(null);
      setPopoverPos(null);
      return;
    }
    event.stopPropagation();
    const rect = span.getBoundingClientRect();
    const bodyRect = reportBodyRef.current.getBoundingClientRect();
    const top = rect.top - bodyRect.top + reportBodyRef.current.scrollTop;
    const left = rect.left - bodyRect.left + reportBodyRef.current.scrollLeft;
    setEditingSpan({
      text: span.textContent,
      type: span.dataset.type,
    });
    setEditValue(span.textContent);
    setPopoverPos({
      top: Math.max(8, top - 76),
      left: Math.max(8, Math.min(left, reportBodyRef.current.clientWidth - 330)),
    });
  }

  function saveInlineEdit() {
    if (!editingSpan) return;
    const next = editValue.trim();
    if (next && next !== editingSpan.text) {
      setReportText((current) => current.replace(editingSpan.text, next));
    }
    setEditingSpan(null);
    setPopoverPos(null);
  }

  function cancelInlineEdit() {
    setEditingSpan(null);
    setPopoverPos(null);
  }

  function handleInlineKeyDown(event) {
    if (event.key === 'Enter') {
      event.preventDefault();
      saveInlineEdit();
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      cancelInlineEdit();
    }
  }

  function jumpToEvidence() {
    const section = toolSourceMap[editingSpan?.type]?.section;
    if (!section) return;
    document.getElementById(`evidence-${section}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    cancelInlineEdit();
  }

  // ---- Safety view ----
  function toggleSafety() {
    review.setActive((value) => !value);
    setEditMode(false);
    setEditingSpan(null);
    setPopoverPos(null);
    clearSafetyUi();
    setSafetyEdit(null);
    setNotice('');
  }

  function keywordPosition(element) {
    const body = reportBodyRef.current;
    const rect = element.getBoundingClientRect();
    const bodyRect = body.getBoundingClientRect();
    const top = rect.top - bodyRect.top + body.scrollTop;
    const left = rect.left - bodyRect.left + body.scrollLeft;
    const above = top - 118;
    return {
      top: above >= body.scrollTop + 4 ? above : top + rect.height + 8,
      left: Math.max(8, Math.min(left, body.clientWidth - 330)),
    };
  }

  function openKeyword(segment, k, element, section) {
    if (safetyEdit || !reportBodyRef.current) return;
    const span = segment.spans[k];
    review.setSelection(spanSelection(safety, segment.unit_id, k));
    setClause(null);
    setKeyword({ uid: segment.unit_id, k, section, type: span.type, oldText: span.text, value: span.text, ...keywordPosition(element) });
  }

  function commitKeyword() {
    if (!keyword) return;
    const { section, uid, k, oldText } = keyword;
    const value = keyword.value.trim();
    setKeyword(null);
    if (!value || value === oldText) return;
    const text = texts[section];
    const item = alignSection(sectionSegments(safety, section), text).find((entry) => entry.uid === uid);
    const span = item?.segment.spans?.[k];
    const at = item && span ? item.start + span.start : -1;
    if (at < 0 || text.slice(at, at + oldText.length) !== oldText) {
      setNotice('This sentence has already been edited; use Edit Report to change it.');
      return;
    }
    review.setTexts({ ...texts, [section]: text.slice(0, at) + value + text.slice(at + oldText.length) });
    setNotice(`Changed “${oldText}” to “${value}”; this sentence is no longer colour-marked.`);
  }

  function handleKeywordKeyDown(event) {
    if (event.key === 'Enter') {
      event.preventDefault();
      commitKeyword();
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      setKeyword(null);
    }
  }

  function revealSafetyEvidence() {
    document.getElementById('evidence-safety')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function selectClause(next) {
    if (safetyEdit) return;
    setKeyword(null);
    setClause(next);
  }

  function openClauseDialog(action) {
    if (!clause) return;
    const snapshot = texts[clause.section];
    setClauseDialog({ ...clause, action, snapshot, value: snapshot.slice(clause.start, clause.end) });
  }

  function commitClause() {
    const dialog = clauseDialog;
    if (!dialog) return;
    const text = texts[dialog.section];
    if (text !== dialog.snapshot) {
      clearSafetyUi();
      setNotice('The report changed; select the sentence again.');
      return;
    }
    let next;
    if (dialog.action === 'delete') {
      const [start, end] = deletionRange(text, dialog.start, dialog.end, dialog.section);
      next = text.slice(0, start) + text.slice(end);
    } else {
      const value = dialog.value.trim();
      if (!value) return;
      next = text.slice(0, dialog.start) + value + text.slice(dialog.end);
    }
    review.setTexts({ ...texts, [dialog.section]: next });
    clearSafetyUi();
    if (dialog.action === 'delete') setNotice('Sentence deleted.');
    else if (next !== text) setNotice('Sentence edited; it is no longer colour-marked.');
  }

  function toggleSafetyEdit() {
    if (safetyEdit) {
      review.setTexts({ findings: safetyEdit.findings, impression: safetyEdit.impression });
      setSafetyEdit(null);
      setNotice('Full-text edit saved; edited sentences are no longer colour-marked.');
      return;
    }
    clearSafetyUi();
    setNotice('');
    setSafetyEdit({ ...texts });
  }

  function restoreDraft() {
    if (!window.confirm('Restore the AI safety draft? Edits made in this view will be discarded.')) return;
    review.setTexts(draftTexts(safety));
    clearSafetyUi();
    setSafetyEdit(null);
    setNotice('AI draft restored.');
  }

  const clauseActions = (
    <span className="safety-clause-actions" role="group" aria-label="Sentence actions" onClick={(event) => event.stopPropagation()}>
      <button type="button" title="Edit this sentence" aria-label="Edit this sentence" onClick={() => openClauseDialog('edit')}>
        <Pencil size={13} />
      </button>
      <button type="button" className="danger" title="Delete this sentence" aria-label="Delete this sentence" onClick={() => openClauseDialog('delete')}>
        <Trash2 size={13} />
      </button>
    </span>
  );

  return (
    <div className="report-paper-container">
      <div className="paper-header-bar">
        <div>
          <div className="paper-hospital-name">Thyroid Ultrasound Diagnostic Report</div>
          <div className="paper-subtitle">
            {safetyView
              ? `Safety draft · rules frozen ${safety?.rules_version?.replace('freeze3-', '') || ''} · every sentence requires clinician review`
              : `AI generated · ${reportData?.report_template_profile || reportData?.summary?.report_template_profile || 'default'} · clinician verification required`}
          </div>
        </div>
        <div className="paper-header-actions">
          <button
            className={`safety-toggle-btn ${safetyView ? 'active' : ''}`}
            disabled={!safetyReady}
            title={safetyReady
              ? 'Show the safety draft with sentence-level review marks'
              : (safety?.error || 'Safety review is available for the default template profile')}
            onClick={toggleSafety}
          >
            <ShieldCheck size={16} />
            {safetyView ? 'Safety review on' : 'Safety review'}
          </button>
          {safetyView ? (
            <button className="edit-toggle-btn" onClick={toggleSafetyEdit}>
              {safetyEdit ? <Save size={16} /> : <Edit3 size={16} />}
              {safetyEdit ? 'Save Changes' : 'Edit Report'}
            </button>
          ) : (
            <button className="edit-toggle-btn" onClick={editMode ? saveEdit : () => setEditMode(true)}>
              {editMode ? <Save size={16} /> : <Edit3 size={16} />}
              {editMode ? 'Save Changes' : 'Edit Report'}
            </button>
          )}
        </div>
      </div>

      {safetyFrames ? (
        <SafetyKeyframes key={reportData?.job_id || reportData?.case_id || 'case'} review={review} />
      ) : (
        <div className="paper-images-section">
          <div className="paper-section-label">Input Ultrasound Images</div>
          <div className="paper-images-grid">
            {imageList.slice(0, 10).map((image, index) => (
              <div className="paper-img-card" key={image.image_id || `${image.path}-${index}`}>
                <img src={buildStaticImageUrl(image.path || image.original_path)} alt={image.region || image.image_id} />
                <div className="paper-img-label">{image.region || image.image_id || `image_${index + 1}`}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="paper-divider" />

      <div
        className="paper-report-body"
        ref={reportBodyRef}
        onClick={handleReportClick}
        onMouseOver={handleMouseOver}
        onMouseOut={handleMouseOut}
      >
        {safetyView ? (
          <div className="report-highlight-area safety-draft">
            <div className={`safety-tier safety-tier-${safety.tier}`}>
              <strong>Review level: {safety.tier_text?.en || safety.tier}</strong>
              <span className="safety-tier-meta">
                {plural(safety.completion_items, 'item')} to complete
                {review.edited.size ? ` · ${plural(review.edited.size, 'sentence')} edited` : ''}
              </span>
            </div>
            {['findings', 'impression'].map((section) => (
              <div className="safety-section" key={section}>
                <p className="safety-heading">{SECTION_HEADING[section]}</p>
                {safetyEdit ? (
                  <textarea
                    className="safety-edit-area"
                    aria-label={SECTION_HEADING[section]}
                    value={safetyEdit[section]}
                    rows={section === 'findings' ? 8 : 4}
                    onChange={(event) => setSafetyEdit({ ...safetyEdit, [section]: event.target.value })}
                  />
                ) : (
                  <SafetyText
                    safety={safety}
                    section={section}
                    text={texts?.[section] || ''}
                    selection={review.selection}
                    clause={clause}
                    actions={clauseActions}
                    onKeyword={openKeyword}
                    onUnit={(segment) => review.setSelection(unitSelection(safety, segment.unit_id))}
                    onClause={selectClause}
                  />
                )}
              </div>
            ))}
          </div>
        ) : editMode ? (
          <div
            ref={editRef}
            className="report-edit-area"
            contentEditable
            suppressContentEditableWarning
          >
            {reportText}
          </div>
        ) : (
          <div
            className="report-highlight-area"
            dangerouslySetInnerHTML={{ __html: highlightedHtml(reportText) }}
          />
        )}

        {safetyView && keyword && (
          <div className="highlight-popover safety-kw-popover" style={{ top: `${keyword.top}px`, left: `${keyword.left}px` }}>
            <div className="popover-source">
              <strong>{KEYWORD_TYPE[keyword.type]?.[0] || keyword.type}</strong>
              <button className="popover-link-btn" onClick={revealSafetyEvidence}>
                <ExternalLink size={13} />
                Evidence
              </button>
            </div>
            <div className="safety-kw-source">
              Source: <code>{KEYWORD_TYPE[keyword.type]?.[1] || 'tool output'}</code>
            </div>
            <div className="popover-edit-row">
              <input
                ref={keywordInputRef}
                value={keyword.value}
                aria-label="Edit the highlighted words"
                onChange={(event) => setKeyword({ ...keyword, value: event.target.value })}
                onKeyDown={handleKeywordKeyDown}
              />
              <button className="popover-ok" onClick={commitKeyword} title="Save the edit">
                <Check size={14} />
              </button>
              <button className="popover-cancel" onClick={() => setKeyword(null)} title="Cancel">
                <X size={14} />
              </button>
            </div>
          </div>
        )}

        {editingSpan && !editMode && !safetyView && (
          <div
            className="highlight-popover"
            style={{
              top: `${popoverPos?.top ?? 8}px`,
              left: `${popoverPos?.left ?? 8}px`,
            }}
          >
            <div className="popover-source">
              <span>Source: <code>{toolSourceMap[editingSpan.type]?.tool || 'unknown'}</code></span>
              <button className="popover-link-btn" onClick={jumpToEvidence}>
                <ExternalLink size={13} />
                Evidence
              </button>
            </div>
            <div className="popover-edit-row">
              <input
                ref={editInputRef}
                value={editValue}
                onChange={(event) => setEditValue(event.target.value)}
                onKeyDown={handleInlineKeyDown}
              />
              <button className="popover-ok" onClick={saveInlineEdit} title="Save inline edit">
                <Check size={14} />
              </button>
              <button className="popover-cancel" onClick={cancelInlineEdit} title="Cancel inline edit">
                <X size={14} />
              </button>
            </div>
          </div>
        )}
      </div>

      <div className={`paper-footer${safetyView ? ' safety-footer' : ''}`}>
        {safetyView ? (
          <>
            <SafetyGuide legend={safety.legend} />
            {(notice || textsChanged || safetyEdit) && (
              <div className="safety-footer-row">
                <span className="safety-notice" role="status">{notice}</span>
                <div className="safety-footer-actions">
                  {safetyEdit && (
                    <button className="paper-cancel-btn" onClick={() => setSafetyEdit(null)}>
                      <X size={15} />
                      Cancel
                    </button>
                  )}
                  {!safetyEdit && textsChanged && (
                    <button className="paper-cancel-btn" onClick={restoreDraft}>
                      <RotateCcw size={15} />
                      Restore AI draft
                    </button>
                  )}
                </div>
              </div>
            )}
          </>
        ) : (
          <>
            <div className="report-legend">
              <span className="report-highlight highlight-dimension">Dimensions</span>
              <span className="report-highlight highlight-level">TI-RADS</span>
              <span className="report-highlight highlight-echo">Echogenicity</span>
            </div>
            {editMode && (
              <button className="paper-cancel-btn" onClick={() => setEditMode(false)}>
                <X size={15} />
                Cancel
              </button>
            )}
          </>
        )}
      </div>

      {clauseDialog && (
        <div className="safety-dialog-backdrop" onClick={() => setClauseDialog(null)}>
          <div
            className="safety-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="safety-dialog-title"
            onClick={(event) => event.stopPropagation()}
            onKeyDown={(event) => {
              if (event.key === 'Escape') setClauseDialog(null);
            }}
          >
            <h3 id="safety-dialog-title">{clauseDialog.action === 'delete' ? 'Delete this sentence' : 'Edit this sentence'}</h3>
            <textarea
              value={clauseDialog.value}
              readOnly={clauseDialog.action === 'delete'}
              autoFocus={clauseDialog.action === 'edit'}
              rows={4}
              onChange={(event) => setClauseDialog({ ...clauseDialog, value: event.target.value })}
            />
            <div className="safety-dialog-actions">
              <button type="button" className="paper-cancel-btn" autoFocus={clauseDialog.action === 'delete'} onClick={() => setClauseDialog(null)}>
                Cancel
              </button>
              <button
                type="button"
                className={clauseDialog.action === 'delete' ? 'safety-danger-btn' : 'edit-toggle-btn'}
                onClick={commitClause}
              >
                {clauseDialog.action === 'delete' ? 'Delete' : 'Save'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
