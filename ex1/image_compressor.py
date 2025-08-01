# Note: You are not allowed to import additional python packages except NumPy
import numpy as np
import cv2

class ImageCompressor:
    # This class is responsible to i) learn the codebook given the training images
    # and ii) compress an input image using the learnt codebook.
    def __init__(self):
        # You can modify the init function to add / remove some fields
        self.mean_image = np.array([])
        self.principal_components = np.array([])
        
    def get_codebook(self):
        # This function should return all information needed for compression
        # as a single numpy array
        
        # TODO: Modify this according to you algorithm
        mean_image_re = np.reshape(self.mean_image, (1, -1)).astype(np.float128)
        principal_components_re = self.principal_components.astype(np.float128)

        codebook = (np.concatenate((mean_image_re, principal_components_re), 0))
        return codebook
    
    def train(self, train_images):
        # Given a list of training images as input, this function should learn the 
        # codebook which will then be used for compression
        
        # ******************************* TODO: Implement this ***********************************************#
        n = len(train_images)
        
        train_r = [np.reshape(train_images[i][:,:,0], -1) for i in range(100)]
        train_g = [np.reshape(train_images[i][:,:,1], -1) for i in range(100)]
        train_b = [np.reshape(train_images[i][:,:,2], -1) for i in range(100)]
        
        mean_r = np.reshape(np.mean(train_r, axis=0), (1,-1))
        mean_g = np.reshape(np.mean(train_g, axis=0), (1,-1))
        mean_b = np.reshape(np.mean(train_b, axis=0), (1,-1))

        train_r_dm = (train_r-mean_r).T
        train_g_dm = (train_g-mean_g).T
        train_b_dm = (train_b-mean_b).T

        u_r,s_r,v_r = np.linalg.svd(train_r_dm, full_matrices=False)
        u_g,s_g,v_g = np.linalg.svd(train_g_dm, full_matrices=False)
        u_b,s_b,v_b = np.linalg.svd(train_b_dm, full_matrices=False)
        
        k = 12

        u_r = (u_r[:,0:k])
        pc_r = u_r.T

        u_g = (u_g[:,0:k])
        pc_g = u_g.T

        u_b = (u_b[:,0:k])
        pc_b = u_b.T

        self.mean_image = np.concatenate((mean_r,mean_g,mean_b))

        self.principal_components = np.concatenate((pc_r,pc_g,pc_b), axis=1)
        return

    def compress(self, test_image):
        # Given a test image, this function should return the compressed representation of the image
        # ******************************* TODO: Implement this ***********************************************#
        
        test_r = np.reshape(test_image[:,:,0], (-1))
        test_g = np.reshape(test_image[:,:,1], (-1))
        test_b = np.reshape(test_image[:,:,2], (-1))
        
        mean_image = self.mean_image
        
        mean_r = mean_image[0]
        mean_g = mean_image[1]
        mean_b = mean_image[2]

        test_r_dm = (test_r-mean_r).T
        test_g_dm = (test_g-mean_g).T
        test_b_dm = (test_b-mean_b).T

        k = 12

        pcr =  self.principal_components[:,:9216]
        pcg =  self.principal_components[:,9216:18432]
        pcb =  self.principal_components[:,18432:27648]

        c_r = np.dot(pcr,test_r_dm)
        c_g = np.dot(pcg,test_g_dm)
        c_b = np.dot(pcb,test_b_dm)

        test_image_compressed = np.concatenate((c_r,c_g,c_b))
        return test_image_compressed.astype(np.float128)


class ImageReconstructor:
    # This class is used on the client side to reconstruct the compressed images.
    def __init__(self, codebook):
        # The codebook learnt by the ImageCompressor is passed as input when
        # initializing the ImageReconstructor
        self.mean_image = codebook[0]
        self.principal_components = codebook[1:]

    def reconstruct(self, test_image_compressed):
        # Given a compressed test image, this function should reconstruct the original image
        # ******************************* TODO: Implement this ***********************************************#
        mean_image = np.reshape(self.mean_image,(3,-1))
        
        mean_r = mean_image[0]
        mean_g = mean_image[1]
        mean_b = mean_image[2]

        k = 12

        pcr =  self.principal_components[:,:9216]
        pcg =  self.principal_components[:,9216:18432]
        pcb =  self.principal_components[:,18432:27648]
        
        c_r = test_image_compressed[:k]
        c_g = test_image_compressed[k:2*k]
        c_b = test_image_compressed[2*k:3*k]

        rc_r = ((np.dot(pcr.T,c_r)).T + mean_r)
        rc_g = ((np.dot(pcg.T,c_g)).T + mean_g)
        rc_b = ((np.dot(pcb.T,c_b)).T + mean_b)

        rc_r = np.reshape(rc_r, (96,-1))
        rc_g = np.reshape(rc_g, (96,-1))
        rc_b = np.reshape(rc_b, (96,-1))

        rc_image = np.zeros((96,96,3))
        for row in range(0,96):
          for column in range(0,96):
            if abs(255 - rc_r[row,column])>abs(rc_r[row,column]):
              rc_image[row,column,0] = 0
            else:
              rc_image[row,column,0] = 255
            if abs(255 - rc_g[row,column])>abs(rc_g[row,column]):
              rc_image[row,column,1] = 0
            else:
              rc_image[row,column,1] = 255
            if (rc_image[row,column,0] == 255) and (rc_image[row,column,1] == 255): 
              rc_image[row,column,2] = 255
            else:
              rc_image[row,column,2] = 0

        test_image_recon = rc_image.astype(np.int64)
        return test_image_recon
