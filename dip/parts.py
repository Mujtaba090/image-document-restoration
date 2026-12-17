"""Connected-component labelling with a safety check."""
import cv2
import numpy as np
from scipy import ndimage


def label_parts(mask):
    """
    Return (n, labels, stats) like cv2.connectedComponentsWithStats.
    Once, in our tests, the label image did not fit the number of parts and the
    program stopped. So the result is checked, and SciPy is used if it is wrong.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if int(labels.min()) >= 0 and int(labels.max()) == n - 1 and len(stats) == n:
        return n, labels, stats
    return label_parts_scipy(mask)


def label_parts_scipy(mask):
    """The same result calculated with SciPy."""
    labels, count = ndimage.label(mask > 0, structure=np.ones((3, 3)))
    area = np.bincount(labels.ravel(), minlength=count + 1)
    stats = np.zeros((count + 1, 5), np.int32)
    stats[0] = 0, 0, mask.shape[1], mask.shape[0], area[0]
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        stats[i] = (cols.start, rows.start, cols.stop - cols.start,
                    rows.stop - rows.start, area[i])
    return count + 1, labels, stats
