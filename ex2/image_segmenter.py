import numpy as np
import random
import math

# Import maxflow (PyMaxflow library) which can be used to solve min-cut problem
import maxflow

# Set seeds for random generators to get reproducible results
random.seed(0)
np.random.seed(0)

def perform_min_cut(unary_potential_foreground, unary_potential_background, pairwise_potential):
    """
    We provide a simple fuction to perform min cut using PyMaxFlow library. You
    may use this function to implement your algorithm if you wish. Feel free to
    modify this function as desired, or implement your own function to perform
    min cut.  

    args:
        unary_potential_foreground - A single channel NumPy array specifying the
            source (foreground) unary potentials for each pixel in the image
        unary_potential_background - A single channel NumPy array specifying the
            sink (background) unary potentials for each pixel in the image
        pairwise_potential - A single channel NumPy array specifying the pairwise
            potentials. We assume a graph where each pixel in the image is 
            connected to its four neighbors (left, right, top, and bottom). 
            Furthermore, we assume that the pairwise potential for all these 4
            edges are same, and set to the value of pairwise_potential at that 
            pixel location
    """    
    
    # create graph
    maxflow_graph = maxflow.Graph[float]()
    
    # add a node for each pixel in the image
    nodeids = maxflow_graph.add_grid_nodes(unary_potential_foreground.shape[:2])

    # Add edges for pairwise potentials. We use 4 connectivety, i.e. each pixel 
    # is connected to its 4 neighbors (up, down, left, right). Also we assume
    # that pairwise potential for all these 4 edges are same
    # Feel free to change this if you wish
    maxflow_graph.add_grid_edges(nodeids, weights=pairwise_potential)

    # Add unary potentials
    maxflow_graph.add_grid_tedges(nodeids, unary_potential_foreground, unary_potential_background)

    maxflow_graph.maxflow()
    
    # Get the segments of the nodes in the grid.
    mask_bg = maxflow_graph.get_grid_segments(nodeids)
    mask_fg = (1 - mask_bg.astype(np.uint8))

    return mask_fg


class ImageSegmenter:
    def __init__(self):
        pass
    
    def segment_image(self, im_rgb, im_aux, im_box):
        # TODO: Modify this function to implement your algorithm
        im_rgb = im_rgb/255.0
        im_aux = im_aux/255.0
        im_box = im_box/255.0
        sh = np.shape(im_aux)
        h = sh[0]
        w = sh[1]

        im_aux_n = np.zeros((h,w))

        for r in range(h):
          for c in range(w):
            im_aux_n[r,c] = (0.2989*im_aux[r][c][0]) + (0.5870*im_aux[r][c][1]) + (0.1140*im_aux[r][c][2])
        
        im_aux = im_aux_n
        
        # Perform simple min cut
        # Foreground potential set to 1 inside box, 0 otherwise
        unary_potential_foreground = im_box.astype(np.float32)
        
        # Background potential set to 0 inside box, 1 everywhere else
        unary_potential_background = 1 - unary_potential_foreground
        
        loc_h = -1
        loc_w = -1

        for r in range(h):
          if (np.any(unary_potential_foreground[r,:]) == 1):
            if (loc_h == -1):
              loc_h = r
              continue
            else:
              temp_r = r
        h_b = temp_r - loc_h + 1

        for c in range(w):
          if (np.any(unary_potential_foreground[:,c]) == 1):
            if (loc_w == -1):
              loc_w = c
              continue
            else:
              temp_c = c
        w_b = temp_c - loc_w + 1                

        # Pairwise potential set to 1 everywhere
        threshold = im_aux.astype(np.float32)
        for r in range(h):
          for c in range(w):
            if(threshold[r,c]>0.5):
              threshold[r,c] = 1
            else:
              threshold[r,c] = 0         

        im_mask = np.zeros_like(unary_potential_foreground)

        for r in range(loc_h,loc_h+h_b):
          for c in range(loc_w,loc_w+w_b):
            im_mask[r,c] = threshold[r,c]
        
        #Perform min cut to get segmentation mask
        unary_potential_foreground = im_box.astype(np.float32)
        unary_potential_foreground[im_box == 0] = -100.0
        unary_potential_background = 1 - unary_potential_foreground
        pairwise_potential = np.ones_like(unary_potential_foreground) * 100.0

        # Compute gradient magnitude of the image
        im_gradient = np.abs(np.gradient(im_rgb))
        im_gradient = np.sqrt(np.sum(im_gradient, axis=0))

        H,W,C = np.shape(im_gradient)
        im_grad_r = np.zeros((H,W))
        im_grad_g = np.zeros((H,W))
        im_grad_b = np.zeros((H,W))

        for i in range(H):
          for j in range(W):
            im_grad_r[i,j] = im_gradient[i,j,0]
            im_grad_g[i,j] = im_gradient[i,j,1]
            im_grad_b[i,j] = im_gradient[i,j,2]
            
        # Set pairwise potentials to a higher value for pixels with strong edges
        pairwise_potential[im_grad_r > 0.35] = 0.0
        pairwise_potential[im_grad_g > 0.35] = 0.0
        pairwise_potential[im_grad_b > 0.35] = 0.0
        im_mask2 = perform_min_cut(unary_potential_foreground, unary_potential_background, pairwise_potential)
       
        for i in range(H):
          for j in range(W):
            if im_mask[i,j]==1:
              if im_mask2[i,j]==0:
                im_mask[i,j]=0
              
        return im_mask*255.0
