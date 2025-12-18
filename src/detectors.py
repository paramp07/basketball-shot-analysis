import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()


def load_frozen_model(path='models/frozen_inference_graph.pb'):
	"""Load a TensorFlow frozen inference graph and return session and tensors.

	Returns: (sess, graph, image_tensor, boxes, scores, classes, num_detections)
	"""
	detection_graph = tf.Graph()
	with detection_graph.as_default():
		od_graph_def = tf.GraphDef()
		with tf.gfile.GFile(path, 'rb') as fid:
			serialized_graph = fid.read()
			od_graph_def.ParseFromString(serialized_graph)
			tf.import_graph_def(od_graph_def, name='')

	sess = tf.Session(graph=detection_graph)

	image_tensor = detection_graph.get_tensor_by_name('image_tensor:0')
	boxes = detection_graph.get_tensor_by_name('detection_boxes:0')
	scores = detection_graph.get_tensor_by_name('detection_scores:0')
	classes = detection_graph.get_tensor_by_name('detection_classes:0')
	num_detections = detection_graph.get_tensor_by_name('num_detections:0')

	return sess, detection_graph, image_tensor, boxes, scores, classes, num_detections


def detect_ball_and_hoop(frame, sess, image_tensor, boxes, scores, classes, num_detections, conf_thresh=0.5):
	"""Run detection on a single BGR frame and return best ball and hoop detections.

	Returns a dict:
	{
	  'ball': {'bbox': [xmin, ymin, xmax, ymax], 'conf': score} or None,
	  'hoop': {'bbox': [xmin, ymin, xmax, ymax], 'conf': score} or None
	}

	Note: model class ids expected: 1 = basketball, 2 = hoop/rim
	"""
	h, w = frame.shape[:2]
	image_expanded = np.expand_dims(frame, axis=0)

	boxes_out, scores_out, classes_out, num_out = sess.run(
		[boxes, scores, classes, num_detections],
		feed_dict={image_tensor: image_expanded}
	)

	best_ball = None
	best_hoop = None
	best_ball_score = 0.0
	best_hoop_score = 0.0

	for i in range(int(num_out[0])):
		score = float(scores_out[0][i])
		if score < conf_thresh:
			continue

		cls = int(classes_out[0][i])
		box = boxes_out[0][i]  # ymin, xmin, ymax, xmax (normalized)
		ymin = int(box[0] * h)
		xmin = int(box[1] * w)
		ymax = int(box[2] * h)
		xmax = int(box[3] * w)

		bbox = [xmin, ymin, xmax, ymax]

		if cls == 1:  # ball
			if score > best_ball_score:
				best_ball_score = score
				best_ball = {'bbox': bbox, 'conf': score}
		elif cls == 2:  # hoop/rim
			if score > best_hoop_score:
				best_hoop_score = score
				best_hoop = {'bbox': bbox, 'conf': score}

	return {'ball': best_ball, 'hoop': best_hoop}


__all__ = ['load_frozen_model', 'detect_ball_and_hoop']

