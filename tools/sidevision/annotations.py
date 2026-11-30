"""Explicit inclusion policy and provenance for model-assisted labels."""
import copy

from .dataset import CLASSES


def model_annotation(frame):
    result = {k: frame[k] for k in ('index', 'width', 'height', 'source_time_s')}
    boxes = []
    for detection in frame['detections']:
        if detection['class_id'] not in CLASSES:
            continue
        box = [max(0, min(frame['width'] if i % 2 == 0 else frame['height'], v))
               for i, v in enumerate(detection['box'])]
        if box[0] < box[2] and box[1] < box[3]:
            boxes.append({'class_id': detection['class_id'], 'box': box})
    result.update(boxes=boxes, reviewed=True, note='', issue='normal', annotation_origin='model_unreviewed')
    return result


def restore_policy(document, frames):
    annotations = {f['index']: copy.deepcopy(f) for f in document['frames']}
    include_untouched = document.get('include_untouched', True)
    if type(include_untouched) is not bool:
        raise ValueError('손대지 않은 장면 포함 설정이 잘못되었습니다.')
    if document.get('inclusion_policy_version') != 2:
        originals = {f['index']: model_annotation(f) for f in frames}
        for index, annotation in annotations.items():
            if annotation['boxes'] != originals[index]['boxes']:
                annotation['annotation_origin'] = 'user_edited'
                annotation['reviewed'] = True
            else:
                annotation['annotation_origin'] = 'legacy_reviewed' if annotation['reviewed'] else 'model_unreviewed'
                annotation['reviewed'] = annotation['reviewed'] or include_untouched
    return annotations, include_untouched


def is_included(annotation, include_untouched):
    if annotation is None:
        return include_untouched
    if annotation.get('annotation_origin') == 'model_unreviewed' and not annotation.get('inclusion_explicit', False):
        return include_untouched
    return annotation['reviewed']


def included_frames(frames, annotations, include_untouched):
    selected = []
    for frame in frames:
        annotation = annotations.get(frame['index'])
        if is_included(annotation, include_untouched):
            item = copy.deepcopy(annotation) if annotation is not None else model_annotation(frame)
            item['reviewed'] = True  # Legacy field means export inclusion in policy v2.
            selected.append(item)
    return selected
