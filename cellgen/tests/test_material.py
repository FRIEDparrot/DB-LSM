from cellgen import MaterialProperty
import numpy

def test_material_property_initialization():
    prop = MaterialProperty(E=200e9, nu=0.3, rho=7800)
    
    tensor1 = prop.get_elasticity_tensor()
    
    # use lambda and mu to initialize another MaterialProperty
    lambda_ = prop.lambda_
    mu = prop.mu
    prop2 = MaterialProperty(lambda_=lambda_, mu=mu, rho=7800)
    tensor2 = prop2.get_elasticity_tensor()

    assert numpy.allclose(tensor1, tensor2), "Elasticity tensors do not match!"

    print("Test passed: Elasticity tensors match :", tensor1)
     
if __name__ == "__main__":
    test_material_property_initialization()
