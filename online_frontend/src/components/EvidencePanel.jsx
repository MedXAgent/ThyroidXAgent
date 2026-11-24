import React from 'react';
import { Boxes, Brain, FileSearch, Ruler, ScanSearch, ShieldCheck } from 'lucide-react';
import { buildStaticImageUrl } from '../config';
import { SafetyInspector } from './SafetyReview';

const toArray = (value) => (Array.isArray(value) ? value : []);
const asPercent = (value) => (typeof value === 'number' && !Number.isNaN(value) ? `${(value * 100).toFixed(1)}%` : '-');
const usablePath = (path, fallback) => (path && !String(path).startsWith('/mock/') ? path : fallback);

function Section({ id, title, icon, active, children }) {
  return (
    <section id={`evidence-${id}`} className={`evidence-section${active ? ' evidence-active' : ''}`}>
      <div className="evidence-section-title">
        {icon}
        <span>{title}</span>
      </div>
      {children}
    </section>
  );
}

function KeyValue({ name, value }) {
  return (
    <div className="evidence-kv">
      <span className="ek">{name}</span>
      <span className="ev">{value || '-'}</span>
    </div>
  );
}

export default function EvidencePanel({ reportData, activeHighlight, review }) {
  if (!reportData) return null;

  const imageInfos = reportData.image_infos || {};
  const imageList = Object.values(imageInfos);
  const noduleImages = imageList.filter((item) => item?.has_nodule);
  const spacingResults = toArray(reportData.spacing_results);
  const segmentResults = toArray(reportData.segment_results);
  const classificationResults = toArray(reportData.classification_results);
  const nklResults = toArray(reportData.nkl_results);
  const fusedNodules = toArray(reportData?.fusion_result?.fused_nodules);
  const executionPlan = reportData.execution_plan || {};
  const evidenceTrace = toArray(reportData.evidence_trace);

  return (
    <aside className="evidence-panel">
      <div className="evidence-header">
        <FileSearch size={17} />
        <span>Evidence & Tool Traces</span>
      </div>
      <div className="evidence-body">
        {review?.active && review.ready && <SafetyInspector review={review} />}
        <Section id="preprocess" title="Preprocessing Artifacts" icon={<Boxes size={16} />} active={activeHighlight === 'preprocess'}>
          <div className="evidence-detail-block">
            <KeyValue name="ROI images" value={imageList.length} />
            <KeyValue name="Nodule candidates" value={noduleImages.length} />
            <KeyValue name="Regions" value={[...new Set(imageList.map((item) => item.region).filter(Boolean))].join(', ')} />
          </div>
          <div className="evidence-images">
            {imageList.slice(0, 9).map((image, index) => (
              <div className="evidence-img-card" key={image.image_id || `${image.path}-${index}`}>
                <img src={buildStaticImageUrl(image.path || image.original_path)} alt={image.region || image.image_id} />
                <div className="evidence-img-info">
                  <span>{image.image_id || `image_${index + 1}`}</span>
                  <span>{image.region || '-'}</span>
                  {image.has_nodule && <strong>Nodule</strong>}
                </div>
              </div>
            ))}
          </div>
        </Section>

        <Section id="plan" title="Planner Execution Plan" icon={<Brain size={16} />} active={activeHighlight === 'plan'}>
          <div className="evidence-detail-block">
            {toArray(executionPlan.stages).length === 0 && <div className="evidence-note">No execution plan artifact found.</div>}
            {toArray(executionPlan.stages).map((stage, index) => (
              <article className="evidence-plan-card" key={stage.stage_id || index}>
                <div className="evidence-plan-title">Stage {stage.stage_id || index + 1}: {stage.stage_name || '-'}</div>
                {toArray(stage.tasks).map((task, taskIndex) => (
                  <div className="evidence-plan-task" key={`${task.tool}-${taskIndex}`}>
                    <code>{task.tool || '-'}</code>
                    <span>{task.description || '-'}</span>
                  </div>
                ))}
              </article>
            ))}
          </div>
        </Section>

        <Section id="basic" title="Basic Tool Outputs" icon={<Ruler size={16} />} active={activeHighlight === 'dimension'}>
          <div className="evidence-detail-block">
            <KeyValue name="spacing_predict count" value={spacingResults.length} />
            <KeyValue name="gland_measure" value={reportData?.gland_measure_result?.success ? 'success' : 'not available'} />
            <KeyValue name="nkl_detector count" value={nklResults.length} />
            <div className="evidence-note">{reportData?.gland_measure_result?.measurement_text || 'No measurement text'}</div>
            <div className="evidence-note">{reportData?.gland_caption?.caption || 'No gland caption'}</div>
          </div>
        </Section>

        <Section id="segment" title="Segmentation Details" icon={<ScanSearch size={16} />} active={activeHighlight === 'echo'}>
          <div className="evidence-detail-block">
            <KeyValue name="Segmented nodules" value={segmentResults.length} />
          </div>
          <div className="evidence-seg-grid">
            {segmentResults.map((item, index) => {
              const info = imageInfos[item.image_id] || {};
              return (
                <article className="evidence-seg-card" key={`${item.image_id}-${index}`}>
                  <div className="evidence-seg-images">
                    <div>
                      <img src={buildStaticImageUrl(usablePath(item.image_path, info.path || info.original_path))} alt="ROI" />
                      <span>ROI</span>
                    </div>
                    <div>
                      <img src={buildStaticImageUrl(usablePath(item.mask_path, item.image_path || info.path || info.original_path))} alt="Mask" />
                      <span>Mask</span>
                    </div>
                  </div>
                  <div className="evidence-seg-meta">
                    <div>{item.image_id || '-'} | {info.region || '-'}</div>
                    <div>{item.diagnosis_label || '-'} ({asPercent(item.diagnosis_confidence)})</div>
                    <div>TI-RADS {item.tirads_level ?? item.tirads ?? '-'}</div>
                  </div>
                </article>
              );
            })}
          </div>
        </Section>

        <Section id="tirads" title="TIRADS Feature Outputs" icon={<ShieldCheck size={16} />} active={activeHighlight === 'level'}>
          <div className="evidence-detail-block">
            <KeyValue name="classification count" value={classificationResults.length} />
            {classificationResults.map((item, index) => {
              const classes = item.classifications || {};
              return (
                <article className="evidence-class-card" key={`${item.image_id}-${index}`}>
                  <div className="evidence-class-title">{item.image_id || `classification_${index + 1}`}</div>
                  {['composition', 'echogenicity', 'echogenic_foci', 'margin', 'shape'].map((key) => {
                    const feature = classes[key] || {};
                    return (
                      <div className="evidence-class-line" key={key}>
                        {key}: {feature.class_name_cn || feature.class_name || '-'} ({asPercent(feature.confidence)})
                      </div>
                    );
                  })}
                </article>
              );
            })}
          </div>
        </Section>

        <Section id="fusion" title="Fusion & Report Trace" icon={<FileSearch size={16} />} active={activeHighlight === 'report'}>
          <div className="evidence-detail-block">
            <KeyValue name="fused nodules" value={fusedNodules.length} />
            {fusedNodules.map((node, index) => (
              <KeyValue
                key={node.nodule_id || index}
                name={`nodule_${node.nodule_id || index + 1}`}
                value={`${node.region || '-'} | refs ${Object.keys(node.images_map || {}).length}`}
              />
            ))}
            {evidenceTrace.map((item, index) => (
              <div className="evidence-note" key={`${item.source}-${index}`}>
                <code>{item.source || 'trace'}</code> {item.field || ''}: {Array.isArray(item.value) ? item.value.join(', ') : String(item.value ?? '')}
              </div>
            ))}
          </div>
        </Section>
      </div>
    </aside>
  );
}
