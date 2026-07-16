import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Edit3, ExternalLink, Save, X } from 'lucide-react';
import { buildStaticImageUrl } from '../config';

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

export default function ReportViewer({ reportData, onHighlightHover }) {
  const [editMode, setEditMode] = useState(false);
  const [reportText, setReportText] = useState(reportData?.report || reportData?.report_final || '');
  const [editingSpan, setEditingSpan] = useState(null);
  const [editValue, setEditValue] = useState('');
  const [popoverPos, setPopoverPos] = useState(null);
  const editRef = useRef(null);
  const editInputRef = useRef(null);
  const reportBodyRef = useRef(null);

  useEffect(() => {
    setReportText(reportData?.report || reportData?.report_final || '');
    setEditMode(false);
    setEditingSpan(null);
    setPopoverPos(null);
  }, [reportData]);

  useEffect(() => {
    if (editingSpan && editInputRef.current) {
      editInputRef.current.focus();
      editInputRef.current.select();
    }
  }, [editingSpan]);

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

  return (
    <div className="report-paper-container">
      <div className="paper-header-bar">
        <div>
          <div className="paper-hospital-name">Thyroid Ultrasound Diagnostic Report</div>
          <div className="paper-subtitle">
            AI generated · {reportData?.report_template_profile || reportData?.summary?.report_template_profile || 'default'} · clinician verification required
          </div>
        </div>
        <button className="edit-toggle-btn" onClick={editMode ? saveEdit : () => setEditMode(true)}>
          {editMode ? <Save size={16} /> : <Edit3 size={16} />}
          {editMode ? 'Save Changes' : 'Edit Report'}
        </button>
      </div>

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

      <div className="paper-divider" />

      <div
        className="paper-report-body"
        ref={reportBodyRef}
        onClick={handleReportClick}
        onMouseOver={handleMouseOver}
        onMouseOut={handleMouseOut}
      >
        {editMode ? (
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

        {editingSpan && !editMode && (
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

      <div className="paper-footer">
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
      </div>
    </div>
  );
}
