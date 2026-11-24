// Safety review in the Review Dashboard: the safety-policy draft with sentence colours, keyword links to
// frames and tool outputs, sentence-level and keyword-level editing, and an evidence inspector.
// The payload is built by thyrgagent/safety_review.py (report_generation_debug.safety).
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, ChevronDown, ChevronUp, ShieldCheck } from 'lucide-react';
import { buildStaticImageUrl } from '../config';

export const SAFETY_COLORS = ['red', 'yellow', 'grey', 'green'];
export const SECTION_HEADING = { findings: '超声所见：', impression: '超声提示：' };
export const LIST = { kind: 'list' };

const COLOR_NAME = { red: 'Red', yellow: 'Yellow', grey: 'Grey', green: 'Green' };
const REGION_ORDER = ['LL', 'ML', 'LR', 'MR', 'M', 'NK'];
const REGION_LABEL = {
  LL: 'Left lobe, longitudinal',
  ML: 'Left lobe, transverse',
  LR: 'Right lobe, longitudinal',
  MR: 'Right lobe, transverse',
  M: 'Bilateral / isthmus, transverse',
  NK: 'Neck',
};
const REGION_SHORT = {
  LL: 'Left · longitudinal',
  ML: 'Left · transverse',
  LR: 'Right · longitudinal',
  MR: 'Right · transverse',
  M: 'Bilateral · transverse',
  NK: 'Neck',
};
const PART_LABEL = { left: 'Left lobe', right: 'Right lobe', isthmus: 'Isthmus', neck: 'Neck', bilateral: 'Side not assigned', unknown: 'Side not assigned' };
const FEATURE_LABEL = { composition: 'Composition', echogenicity: 'Echogenicity', echogenic_foci: 'Echogenic foci', margin: 'Margin', shape: 'Aspect ratio' };
export const KEYWORD_TYPE = {
  dimension: ['Gland dimension', 'gland_measure + spacing_predict'],
  withheld: ['Measurement not written', 'gland_measure + spacing_predict'],
  location: ['Nodule location', 'nodule_segment + nodule_fusion'],
  composition: ['Composition', 'tirads_classifier'],
  echogenicity: ['Echogenicity', 'tirads_classifier'],
  margin: ['Margin', 'tirads_classifier'],
  shape: ['Aspect ratio', 'tirads_classifier'],
  echogenic_foci: ['Echogenic foci', 'tirads_classifier'],
  size: ['Nodule size', 'nodule_segment + spacing_predict'],
  vascularity: ['Vascularity', 'colour Doppler frames'],
  tirads: ['TI-RADS level', 'nodule_segment (TI-RADS head)'],
  absence: ['Negative statement', 'nodule_segment + image classifier'],
  no_images: ['No images', 'region classifier'],
  undetermined: ['Undetermined finding', 'nodule_segment + image classifier'],
  lymph_node: ['Lymph node', 'nkl_detector'],
  gland_caption: ['Gland description', 'gland_caption'],
};
const DIM_LABEL = {
  left_length: 'Left lobe length', left_width: 'Left lobe width', left_thickness: 'Left lobe thickness',
  right_length: 'Right lobe length', right_width: 'Right lobe width', right_thickness: 'Right lobe thickness',
  isthmus: 'Isthmus thickness',
};
const SOURCE_TEXT = { measured: 'Measured', clipped: 'Measured (was clipped; raw value written)', filled: 'View missing', missing: 'None' };
const REASON_TEXT = {
  within_plausible_range: 'Within the plausible range',
  clipped_raw_value_restored: 'Was clipped; raw value written',
  outside_plausible_range: 'Raw value outside the plausible range; not written',
  missing_view_filled_value_withheld: 'View missing; not written',
  default_scale_withheld: 'No scale prediction on the measurement frame (default 0.15 mm/px); not written',
  not_measured: 'Not measured',
};
const CLAUSE_RE = /[^。！？；;\n]+[。！？；;]?|[。！？；;\n]/g;
const SEPARATOR_ONLY = /^[\s；;。，,]*$/;

const pct = (v) => (typeof v === 'number' && Number.isFinite(v) ? `${Math.round(v * 100)}%` : '-');
const num3 = (v) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(3) : '-');
const sizeText = (s) => (Array.isArray(s) && s.length ? `${s.join('×')} mm` : 'no size');
const count = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const unique = (ids) => [...new Set(ids)];
const flagText = (flag) => flag.message_en || flag.message;
const activate = (handler) => (event) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    handler(event);
  }
};

export function draftTexts(safety) {
  return safety?.draft ? { findings: safety.draft.findings || '', impression: safety.draft.impression || '' } : null;
}

// Locate each AI sentence in the current text, in order; sentences no longer found were edited.
export function alignSection(segments, text) {
  const out = [];
  let cursor = 0;
  for (const segment of segments) {
    if (!segment.text) continue;
    const start = text.indexOf(segment.text, cursor);
    if (start < 0) continue;
    out.push({ uid: segment.unit_id, start, end: start + segment.text.length, segment });
    cursor = start + segment.text.length;
  }
  return out;
}

export const sectionSegments = (safety, section) => safety.segments.filter((segment) => segment.section === section);

function editedUnits(safety, texts) {
  const edited = new Set();
  for (const section of ['findings', 'impression']) {
    const segments = sectionSegments(safety, section);
    const aligned = new Set(alignSection(segments, texts[section] || '').map((item) => item.uid));
    segments.forEach((segment) => {
      if (!aligned.has(segment.unit_id)) edited.add(segment.unit_id);
    });
  }
  return edited;
}

export function useSafetyReview(reportData) {
  const safety = reportData?.report_generation_debug?.safety;
  const ready = Boolean(safety && !safety.error && Array.isArray(safety.segments) && safety.draft);
  const [active, setActive] = useState(false);
  const [selection, setSelection] = useState(LIST);
  const [texts, setTexts] = useState(() => draftTexts(safety));

  useEffect(() => {
    setActive(false);
    setSelection(LIST);
    setTexts(draftTexts(reportData?.report_generation_debug?.safety));
  }, [reportData]);

  const edited = useMemo(() => (ready && texts ? editedUnits(safety, texts) : new Set()), [ready, safety, texts]);
  return { safety, ready, active, setActive, selection, setSelection, texts, setTexts, edited };
}

const segmentOf = (safety, uid) => safety.segments.find((segment) => segment.unit_id === uid);
const validFrames = (safety, ids) => unique((ids || []).filter((id) => safety.frames?.[id]));

export function spanSelection(safety, uid, k) {
  const span = segmentOf(safety, uid)?.spans?.[k];
  const frames = validFrames(safety, span?.images);
  return { kind: 'span', uid, k, frames, frame: frames[0] || '' };
}

export function unitSelection(safety, uid) {
  const segment = segmentOf(safety, uid);
  if (!segment) return LIST;
  const review = Object.values(segment.feature_review || {}).map((value) => value.source_image);
  const frames = validFrames(safety, [...(segment.spans || []).flatMap((span) => span.images || []), ...review]);
  return { kind: 'unit', uid, frames, frame: frames[0] || '' };
}

function frameSelection(current, id) {
  if ((current.kind === 'span' || current.kind === 'unit') && (current.frames || []).includes(id)) return { ...current, frame: id };
  return { kind: 'frame', frames: [id], frame: id };
}

function frameName(frame) {
  if (!frame) return '-';
  return `${frame.region || '?'} · ${frame.video_frame_index != null ? `frame ${frame.video_frame_index}` : frame.image_id}`;
}

function frameStatus(frame) {
  const seg = frame.segmentation;
  if (seg?.nodule_detected === true) return { kind: 'detected', label: 'Nodule', detail: seg.tirads_level ? `TI-RADS ${seg.tirads_level}` : 'no grade' };
  if (frame.lymph_node?.abnormal) return { kind: 'lymph', label: 'Abnormal LN', detail: 'model prompt' };
  if (frame.classifier_has_nodule) return { kind: 'suspected', label: 'Suspected', detail: 'classifier only' };
  if (seg?.nodule_detected === false) return { kind: 'negative', label: 'No nodule', detail: 'segmentation' };
  if (frame.classifier_has_nodule === false) return { kind: 'negative', label: 'No nodule', detail: 'classifier' };
  return { kind: 'unknown', label: 'No result', detail: '' };
}

function dimLine(v) {
  const parts = [SOURCE_TEXT[v.source] || v.source || '-'];
  if (typeof v.raw_mm === 'number') parts.push(`raw value ${v.raw_mm} mm`);
  if (v.reason && !['within_plausible_range', 'clipped_raw_value_restored'].includes(v.reason)) parts.push(REASON_TEXT[v.reason] || v.reason);
  if (v.scale) parts.push(v.scale === 'predicted' ? 'scale: predicted' : 'scale: default');
  return parts.join('; ');
}

function spanLines(span, frames) {
  const v = span.values || {};
  const images = span.images || [];
  switch (span.type) {
    case 'dimension':
      return [dimLine(v)];
    case 'withheld':
      if (v.dims) {
        return Object.entries(v.dims).map(([d, x]) => `${DIM_LABEL[d] || d}: ${REASON_TEXT[x.reason] || x.reason || '-'}${typeof x.raw_mm === 'number' ? ` (raw value ${x.raw_mm} mm)` : ''}`);
      }
      return ['No usable size from the tools (no pixel spacing or empty segmentation)'];
    case 'composition':
    case 'echogenicity':
    case 'margin':
    case 'shape':
    case 'echogenic_foci': {
      const probs = Object.entries(v.probabilities || {}).sort((a, b) => b[1] - a[1]).map(([k, p]) => `${k} ${pct(p)}`).join(', ');
      const label = frames[v.representative_image]?.classification?.[span.type]?.label || v.label_cn || '-';
      return [`Tool result: ${label} (confidence ${pct(v.confidence)})`, probs ? `Class probabilities: ${probs}` : ''].filter(Boolean);
    }
    case 'size': {
      const instances = v.instances || [];
      const list = instances.map((n) => `${sizeText(n.size_mm)} (${count((n.images || []).length, 'frame')})`).join('; ');
      const scale = v.spacing_mm_per_px ? `Scale ${num3(v.spacing_mm_per_px.x)}×${num3(v.spacing_mm_per_px.y)} mm/px` : 'Scale: none';
      return [`Written: largest detection ${sizeText(v.size_mm)}`, `Detections at this location: ${instances.length}${list ? ` — ${list}` : ''}`, scale];
    }
    case 'vascularity':
      if ('case_has_doppler' in v) {
        return [v.case_has_doppler ? `Colour Doppler frames in this case: ${images.length}` : 'No colour Doppler image in this case; the system makes no vascularity statement'];
      }
      return [(v.doppler_images || []).length ? `Colour Doppler frames of this nodule: ${v.doppler_images.length}` : 'No colour Doppler image of this nodule; the system makes no vascularity statement'];
    case 'tirads':
      return Object.entries(v.per_image || {}).map(([id, x]) => `${frameName(frames[id])}: TI-RADS ${x.level ?? '-'} (confidence ${pct(x.confidence)})`);
    case 'absence':
      return [
        `No nodule was segmented on the ${count(images.length, 'frame')} of this location`,
        (v.classifier_positive || []).length ? `The image classifier suggested a nodule on ${count(v.classifier_positive.length, 'frame')}` : 'The image classifier did not suggest a nodule either',
      ];
    case 'no_images':
      return ['No frame of this location; the system did not assess it'];
    case 'undetermined':
      return [
        (v.unassigned_detection_images || []).length ? `Detections without an assigned side on transverse (bilateral / isthmus) frames: ${count(v.unassigned_detection_images.length, 'frame')}` : '',
        (v.classifier_positive || []).length ? `The classifier suggested a nodule but none was segmented: ${count(v.classifier_positive.length, 'frame')}` : '',
      ].filter(Boolean);
    case 'lymph_node': {
      const entries = Object.entries(v.per_image || {});
      if (!entries.length) return ['No neck frame; lymph-node classification was not run'];
      return entries.map(([id, x]) => `${frameName(frames[id])}: ${x ? `${x.abnormal ? 'abnormal' : 'no abnormality'} (confidence ${pct(x.confidence)})` : 'no result'}`);
    }
    case 'location':
      return [v.instances != null ? `Detections at this location: ${v.instances}, on ${count(images.length, 'frame')}` : `Frames with a detection at this location: ${images.length}`];
    case 'gland_caption':
      return [`Frames used by the gland description model: ${images.length}`];
    default:
      return [];
  }
}

function metaRows(frame, fused) {
  const rows = [['Region', REGION_LABEL[frame.region] || frame.region || '-']];
  if (frame.video_frame_index != null) rows.push(['Video frame', String(frame.video_frame_index)]);
  rows.push(['Image classifier', frame.classifier_has_nodule ? 'Nodule suggested' : 'No nodule suggested']);
  const seg = frame.segmentation;
  if (seg) {
    rows.push(['Segmentation', seg.nodule_detected ? `Detected, area ${seg.area_pixels ?? '-'} px` : 'Not detected']);
    rows.push(['TI-RADS', seg.tirads_level ? `${seg.tirads_level} (confidence ${pct(seg.tirads_confidence)})` : '-']);
    if (Array.isArray(seg.tirads_probabilities)) {
      rows.push(['Level probabilities', seg.tirads_probabilities.map((p, i) => `${i + 1}: ${pct(p)}`).join(', ')]);
    }
    rows.push(['Benign / malignant', `${seg.diagnosis_label || '-'} (P malignant ${pct(seg.probability_malignant)})`]);
  }
  for (const [key, value] of Object.entries(frame.classification || {})) {
    rows.push([FEATURE_LABEL[key] || key, `${value.label || value.label_cn || '-'} (confidence ${pct(value.confidence)})`]);
  }
  if (frame.spacing_mm_per_px) rows.push(['Scale', `${num3(frame.spacing_mm_per_px.x)}×${num3(frame.spacing_mm_per_px.y)} mm/px`]);
  if (frame.lymph_node) rows.push(['Lymph node', `${frame.lymph_node.abnormal ? 'Abnormal' : 'No abnormality'} (confidence ${pct(frame.lymph_node.confidence)})`]);
  const nodules = fused.filter((n) => (n.images || []).includes(frame.image_id));
  if (nodules.length) {
    rows.push(['Fused detection', nodules.map((n) => `${PART_LABEL[n.region] || n.region} ${sizeText(n.size_mm)}${n.in_report ? '' : ' (not in report)'}`).join('; ')]);
  }
  return rows;
}

function segmentTooltip(segment, legend) {
  if (segment.flags?.length) return segment.flags.map(flagText).join('\n');
  return legend?.green?.description_en || 'No safety rule was triggered; this does not mean the statement is verified.';
}

function SafetyThumb({ frame, current, linked, small, onClick }) {
  if (!frame) return null;
  const status = frameStatus(frame);
  const label = `${REGION_LABEL[frame.region] || frame.region} · ${frameName(frame)} · ${status.label}${status.detail ? ` (${status.detail})` : ''}`;
  return (
    <button
      type="button"
      className={`safety-thumb safety-state-${status.kind}${small ? ' small' : ''}${current ? ' current' : ''}${linked ? ' linked' : ''}`}
      title={label}
      aria-label={label}
      aria-pressed={Boolean(current)}
      onClick={onClick}
    >
      <span className="safety-thumb-image">
        <img src={buildStaticImageUrl(frame.roi_path || frame.original_path)} alt={label} loading="lazy" />
        <span className="safety-thumb-id">{frame.video_frame_index != null ? `#${frame.video_frame_index}` : frame.image_id}</span>
      </span>
      <span className="safety-thumb-info">
        <strong>{status.label}</strong>
        {status.detail && <span>{status.detail}</span>}
      </span>
    </button>
  );
}

// Frames grouped by view; video keyframes start collapsed.
export function SafetyKeyframes({ review }) {
  const { safety, selection, setSelection } = review;
  const frames = safety.frames || {};
  const ids = Object.keys(frames);
  const isVideo = ids.some((id) => frames[id].video_frame_index != null);
  const [open, setOpen] = useState(!isVideo);
  const detected = ids.filter((id) => frames[id].segmentation?.nodule_detected).length;
  const regions = safety.regions || {};
  const codes = [...REGION_ORDER, ...Object.keys(regions).filter((code) => !REGION_ORDER.includes(code))].filter((code) => regions[code]?.length);
  const missing = REGION_ORDER.filter((code) => !regions[code]?.length);

  return (
    <div className="paper-images-section safety-frames">
      <div className="safety-frames-head">
        <div className="paper-section-label">{isVideo ? 'Video keyframes' : 'Input ultrasound images'} · {ids.length}</div>
        <span className="safety-frames-meta">
          Nodule segmented on {detected} of {ids.length}
          {missing.length > 0 && <> · no frame: {missing.join(', ')}</>}
        </span>
        <button type="button" className="safety-frames-toggle" aria-expanded={open} onClick={() => setOpen((value) => !value)}>
          {open ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
          {open ? 'Collapse' : 'Expand'}
        </button>
      </div>
      {open && (
        <>
          <div className="safety-frame-groups">
            {codes.map((code) => {
              const list = [...(regions[code] || [])].sort((a, b) => (frames[a]?.video_frame_index ?? Infinity) - (frames[b]?.video_frame_index ?? Infinity));
              return (
                <div className="safety-frame-group" key={code}>
                  <div className="safety-frame-group-label" title={REGION_LABEL[code] || code}>
                    <b>{code}</b> {REGION_SHORT[code] || code}
                  </div>
                  <div className="safety-frame-group-thumbs">
                    {list.map((id) => (
                      <SafetyThumb
                        key={id}
                        frame={frames[id]}
                        current={selection.frame === id}
                        linked={selection.kind !== 'frame' && (selection.frames || []).includes(id) && selection.frame !== id}
                        onClick={() => setSelection(frameSelection(selection, id))}
                      />
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
          <p className="safety-frames-note">
            Model outputs: no detection does not exclude a lesion; several frames may show one nodule. Blue: current frame; orange: linked frames.
          </p>
        </>
      )}
    </div>
  );
}

// One report section rendered from the current text: AI sentences that are still present keep their colour and
// keywords; text edited by the physician is shown without colour.
export function SafetyText({ safety, section, text, selection, clause, actions, onKeyword, onUnit, onClause }) {
  const aligned = alignSection(sectionSegments(safety, section), text);
  const nodes = [];
  let cursor = 0;
  const isClause = (start, end) => clause?.section === section && clause.start === start && clause.end === end;

  const pushGap = (gap, offset) => {
    let at = offset;
    for (const part of gap.match(CLAUSE_RE) || []) {
      const start = at;
      const end = at + part.length;
      if (SEPARATOR_ONLY.test(part)) {
        nodes.push(<React.Fragment key={`s${start}`}>{part}</React.Fragment>);
      } else {
        const selected = isClause(start, end);
        const pick = (event) => {
          event.stopPropagation();
          onClause({ section, start, end, uid: null });
        };
        nodes.push(
          <span
            key={`e${start}`}
            className={`safety-seg safety-edited${selected ? ' clause-selected' : ''}`}
            role="button"
            tabIndex={0}
            title="Edited by the physician (no longer colour-marked)"
            onClick={pick}
            onKeyDown={activate(pick)}
          >
            {part}
          </span>,
        );
        if (selected) nodes.push(<React.Fragment key={`a${start}`}>{actions}</React.Fragment>);
      }
      at = end;
    }
  };

  for (const item of aligned) {
    if (item.start > cursor) pushGap(text.slice(cursor, item.start), cursor);
    const segment = item.segment;
    const inner = [];
    let c = 0;
    (segment.spans || []).forEach((span, k) => {
      if (span.start < c || span.end > segment.text.length) return;
      if (span.start > c) inner.push(<React.Fragment key={`t${c}`}>{segment.text.slice(c, span.start)}</React.Fragment>);
      const active = selection.kind === 'span' && selection.uid === segment.unit_id && selection.k === k;
      const open = (event) => {
        event.stopPropagation();
        onKeyword(segment, k, event.currentTarget, section);
      };
      inner.push(
        <span
          key={`k${k}`}
          className={`safety-kw${active ? ' active' : ''}`}
          role="button"
          tabIndex={0}
          title={`${KEYWORD_TYPE[span.type]?.[0] || span.type}: edit, or open the linked evidence`}
          onClick={open}
          onKeyDown={activate(open)}
        >
          {span.text}
        </span>,
      );
      c = span.end;
    });
    if (c < segment.text.length) inner.push(<React.Fragment key={`t${c}`}>{segment.text.slice(c)}</React.Fragment>);
    const unitSelected = (selection.kind === 'unit' || selection.kind === 'span') && selection.uid === segment.unit_id;
    const selected = isClause(item.start, item.end);
    const pick = (event) => {
      event.stopPropagation();
      onUnit(segment);
      onClause({ section, start: item.start, end: item.end, uid: segment.unit_id });
    };
    nodes.push(
      <span
        key={segment.unit_id}
        data-unit-id={segment.unit_id}
        className={`safety-seg safety-${segment.color}${unitSelected ? ' selected' : ''}${selected ? ' clause-selected' : ''}`}
        role="button"
        tabIndex={0}
        title={`${segmentTooltip(segment, safety.legend)}\n(click to edit or delete this sentence)`}
        onClick={pick}
        onKeyDown={(event) => {
          if (event.target === event.currentTarget) activate(pick)(event);
        }}
      >
        {inner}
      </span>,
    );
    if (selected) nodes.push(<React.Fragment key={`a${segment.unit_id}`}>{actions}</React.Fragment>);
    cursor = item.end;
  }
  if (cursor < text.length) pushGap(text.slice(cursor), cursor);
  return <div className="safety-text">{nodes.length ? nodes : <span className="safety-empty">(empty)</span>}</div>;
}

export function SafetyGuide({ legend }) {
  return (
    <div className="safety-guide">
      <div className="safety-guide-head">
        <span className="safety-guide-title">Report colour guide</span>
        <span className="safety-guide-note">
          <span className="safety-guide-edited">Dashed underline</span>: edited by the physician (no longer marked)
        </span>
      </div>
      <dl className="safety-guide-grid">
        {SAFETY_COLORS.map((color) => (
          <div key={color}>
            <dt>
              <span className={`safety-chip safety-${color}`}>{COLOR_NAME[color]}</span>
              <strong>{legend?.[color]?.en || color}</strong>
            </dt>
            <dd>{legend?.[color]?.description_en || ''}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = src;
  });
}

// ROI image with the segmentation mask drawn as a translucent fill and a contour.
function FrameOverlay({ frame, showMask }) {
  const canvasRef = useRef(null);
  const [status, setStatus] = useState('loading');
  const roiSrc = buildStaticImageUrl(frame.roi_path || frame.original_path);
  const maskSrc = frame.segmentation?.mask_path ? buildStaticImageUrl(frame.segmentation.mask_path) : '';

  useEffect(() => {
    let cancelled = false;
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    setStatus('loading');
    (async () => {
      try {
        const roi = await loadImage(roiSrc);
        if (cancelled) return;
        canvas.width = roi.naturalWidth;
        canvas.height = roi.naturalHeight;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(roi, 0, 0);
        if (!maskSrc) {
          setStatus('no-mask');
          return;
        }
        if (!showMask) {
          setStatus('ready');
          return;
        }
        const mask = await loadImage(maskSrc);
        if (cancelled) return;
        const off = document.createElement('canvas');
        off.width = canvas.width;
        off.height = canvas.height;
        const octx = off.getContext('2d');
        octx.drawImage(mask, 0, 0, off.width, off.height);
        const m = octx.getImageData(0, 0, off.width, off.height);
        const out = octx.createImageData(off.width, off.height);
        const W = off.width;
        const N = W * off.height;
        const on = (i) => i >= 0 && i < N && m.data[i * 4] > 127;
        for (let i = 0; i < N; i += 1) {
          if (!on(i)) continue;
          const edge = !on(i - 1) || !on(i + 1) || !on(i - W) || !on(i + W);
          out.data[i * 4] = 255;
          out.data[i * 4 + 1] = edge ? 214 : 80;
          out.data[i * 4 + 2] = edge ? 0 : 80;
          out.data[i * 4 + 3] = edge ? 255 : 70;
        }
        octx.putImageData(out, 0, 0);
        ctx.drawImage(off, 0, 0);
        setStatus('ready');
      } catch {
        if (!cancelled) setStatus('error');
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [roiSrc, maskSrc, showMask]);

  const message = { loading: 'Loading…', 'no-mask': 'No segmentation on this frame', error: 'Image could not be loaded' }[status];
  return (
    <div className="safety-frame-image">
      <canvas ref={canvasRef} width={320} height={240} data-state={status} />
      {message && <span className="safety-frame-status">{message}</span>}
    </div>
  );
}

function FrameEvidence({ frame, fused, showMask, onShowMask }) {
  const hasMask = Boolean(frame.segmentation?.mask_path);
  return (
    <div className="safety-frame">
      <div className="safety-frame-title">
        {REGION_LABEL[frame.region] || frame.region} · {frame.video_frame_index != null ? `video frame ${frame.video_frame_index}` : frame.image_id}
      </div>
      <div className="safety-frame-pair">
        <figure>
          <figcaption>ROI image</figcaption>
          <div className="safety-frame-image">
            <img src={buildStaticImageUrl(frame.roi_path || frame.original_path)} alt={`ROI ${frame.image_id}`} />
          </div>
        </figure>
        <figure>
          <figcaption>Segmentation overlay</figcaption>
          <FrameOverlay frame={frame} showMask={showMask} />
        </figure>
      </div>
      <div className="safety-frame-bar">
        {hasMask ? (
          <label>
            <input type="checkbox" checked={showMask} onChange={(event) => onShowMask(event.target.checked)} />
            Show segmentation
          </label>
        ) : (
          <span>No segmentation on this frame</span>
        )}
      </div>
      <table className="safety-meta">
        <tbody>
          {metaRows(frame, fused).map(([name, value]) => (
            <tr key={name}>
              <th>{name}</th>
              <td>{value}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// Right-panel inspector: the prompts of the case, or the evidence of the selected sentence, keyword or frame.
export function SafetyInspector({ review }) {
  const { safety, selection, setSelection, edited } = review;
  const [showMask, setShowMask] = useState(true);
  const ref = useRef(null);
  const frames = safety.frames || {};
  const legend = safety.legend || {};

  // Bring the top of the inspector into view when the selection changes.
  useEffect(() => {
    const section = ref.current;
    const body = section?.closest('.evidence-body');
    if (!section || !body) return;
    const top = section.getBoundingClientRect().top - body.getBoundingClientRect().top;
    if (top < 0 || top > body.clientHeight - 80) body.scrollTo({ top: body.scrollTop + top - 12, behavior: 'smooth' });
  }, [selection]);

  const openUnit = (uid) => {
    setSelection(unitSelection(safety, uid));
    const target = document.querySelector(`[data-unit-id="${CSS.escape(uid)}"]`);
    target?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  if (selection.kind === 'list') {
    const items = safety.segments.filter((segment) => segment.color !== 'green');
    return (
      <section className="evidence-section safety-inspector" id="evidence-safety" ref={ref}>
        <div className="evidence-section-title">
          <ShieldCheck size={16} />
          <span>Safety review · prompts in this case ({items.length})</span>
        </div>
        <div className="evidence-note">
          Click a prompt, a sentence or an underlined word in the report, or a frame, to open the linked frames and tool outputs.
        </div>
        <div className="safety-prompt-list">
          {items.length === 0 && <div className="safety-line">No safety rule triggered in this case; routine review still applies.</div>}
          {items.map((segment) => (
            <button type="button" key={segment.unit_id} className={`safety-prompt safety-prompt-${segment.color}`} onClick={() => openUnit(segment.unit_id)}>
              <span className="safety-dot" />
              <span className="safety-prompt-text">
                <span>{segment.text}</span>
                {segment.flags.map((flag, i) => (
                  <small key={`${flag.rule}-${i}`}>{flagText(flag)}</small>
                ))}
              </span>
              {edited.has(segment.unit_id) && <span className="safety-edited-tag">Edited</span>}
            </button>
          ))}
        </div>
      </section>
    );
  }

  const segment = selection.uid ? segmentOf(safety, selection.uid) : null;
  const span = selection.kind === 'span' && segment ? segment.spans?.[selection.k] : null;
  let title = 'Frame';
  if (span) title = `${KEYWORD_TYPE[span.type]?.[0] || span.type}: “${span.text}”`;
  else if (segment) title = `Sentence: ${segment.text.length > 30 ? `${segment.text.slice(0, 30)}…` : segment.text}`;
  const frame = frames[selection.frame];
  const gaps = Object.entries(segment?.feature_review || {}).filter(([, value]) => value.status !== 'available');

  return (
    <section className="evidence-section safety-inspector" id="evidence-safety" ref={ref}>
      <div className="safety-insp-head">
        <button type="button" className="safety-back" onClick={() => setSelection(LIST)}>
          <ArrowLeft size={14} />
          Prompts
        </button>
        {segment && <span className={`safety-chip safety-${segment.color}`}>{legend[segment.color]?.en || segment.color}</span>}
        {segment && edited.has(segment.unit_id) && <span className="safety-edited-tag">Edited</span>}
      </div>
      <div className="safety-insp-title">{title}</div>
      {segment && (segment.flags.length
        ? segment.flags.map((flag, i) => (
          <div key={`${flag.rule}-${i}`} className={`safety-flagline safety-${flag.level === 'complete' ? 'grey' : flag.level}`}>{flagText(flag)}</div>
        ))
        : <div className="safety-line">No safety rule triggered for this sentence.</div>)}
      {span && spanLines(span, frames).map((line, i) => <div key={i} className="safety-line">{line}</div>)}
      {span && !(span.images || []).length && <div className="safety-line muted">No frame is linked to this item.</div>}
      {segment && !span && (segment.spans || []).length > 0 && (
        <div className="safety-line muted">
          Words in this sentence:{' '}
          {segment.spans.map((item, k) => (
            <button type="button" key={k} className="safety-link" onClick={() => setSelection(spanSelection(safety, segment.unit_id, k))}>
              {item.text}
            </button>
          ))}
        </div>
      )}
      {gaps.map(([field, value]) => {
        const source = frames[value.source_image];
        return (
          <div className="safety-line safety-feature-gap" key={field}>
            <strong>{FEATURE_LABEL[field] || field}: not written automatically</strong>
            <div>Tool label: {value.raw?.class_name || value.raw?.class_name_cn || 'none'}</div>
            {source && (
              <button type="button" className="safety-link" onClick={() => setSelection(frameSelection(selection, value.source_image))}>
                {frameName(source)}
              </button>
            )}
          </div>
        );
      })}
      {(selection.frames || []).length > 1 && (
        <>
          <div className="safety-chooser-label">Linked frames ({selection.frames.length})</div>
          <div className="safety-chooser">
            {selection.frames.map((id) => (
              <SafetyThumb key={id} frame={frames[id]} small current={id === selection.frame} onClick={() => setSelection({ ...selection, frame: id })} />
            ))}
          </div>
        </>
      )}
      {frame ? (
        <FrameEvidence frame={frame} fused={safety.fused_nodules || []} showMask={showMask} onShowMask={setShowMask} />
      ) : (
        !span && <div className="safety-line muted">No linked frame.</div>
      )}
    </section>
  );
}
