from cellgen import MaterialProperty
import numpy

def test_material_property_initialization():
    prop = MaterialProperty(E=200e9, nu=0.3, rho=7800)
    
    tensor1 = prop.elasticity_tensor_viogt()
    
    # use lambda and mu to initialize another MaterialProperty
    lambda_ = prop.lmbda
    mu = prop.mu
    prop2 = MaterialProperty(lmbda=lambda_, mu=mu, rho=7800)
    tensor2 = prop2.elasticity_tensor_viogt()

    assert numpy.allclose(tensor1, tensor2), "Elasticity tensors do not match!"

    print("Test passed: Elasticity tensors match :", tensor1)
     
if __name__ == "__main__":
    test_material_property_initialization()
