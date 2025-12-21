"""
Simple Pyadjoint Example: Custom Vector Type with Addition Operation

This example demonstrates:
1. Creating an overloaded data type (MyVector)
2. Implementing a Block for operations (AdditionBlock)
3. Using the automatic differentiation framework
"""

import numpy as np
from pyadjoint import Tape, Block, OverloadedType
from pyadjoint.overloaded_type import register_overloaded_type
from pyadjoint import set_working_tape, annotate_tape

# ============================================================================
# STEP 1: Create an Overloaded Data Type
# ============================================================================

class MyVector(np.ndarray, OverloadedType):
    """
    A simple vector class that supports automatic differentiation.

    This class inherits from:
    - np.ndarray: To get numpy array functionality
    - OverloadedType: To participate in automatic differentiation
    """

    def __new__(cls, data):
        """Create a new MyVector instance."""
        obj = np.asarray(data).view(cls)
        return obj

    def _ad_create_checkpoint(self):
        """
        Save the current state for adjoint computation.
        This is called when we need to remember values for backward pass.
        """
        return self.copy()

    def _ad_restore_at_checkpoint(self, checkpoint):
        """
        Restore the state from a checkpoint.
        This is used during adjoint computation.
        """
        return checkpoint

    def _ad_mul(self, other):
        """Define scalar multiplication for adjoint computation."""
        return MyVector(np.array(self) * other)

    def _ad_add(self, other):
        """Define addition for adjoint computation."""
        return MyVector(np.array(self) + np.array(other))

    def _ad_dot(self, other):
        """Define dot product for adjoint computation."""
        return np.dot(self, other)

    def _ad_copy(self):
        """Create a copy of this vector."""
        return MyVector(self.copy())

    def _ad_dim(self):
        """Return the dimension of this vector."""
        return len(self)

    def _ad_imul(self, other):
        """In-place scalar multiplication."""
        self[:] = self * other

    def _ad_iadd(self, other):
        """In-place addition."""
        self[:] = self + other


# Register the overloaded type so pyadjoint knows about it
register_overloaded_type(MyVector)


# ============================================================================
# STEP 2: Implement a Block for Vector Addition
# ============================================================================

class AdditionBlock(Block):
    """
    A Block that represents vector addition: c = a + b

    This block needs to implement:
    - evaluate_adj_component: for reverse-mode (adjoint) differentiation
    - evaluate_tlm_component: for forward-mode (tangent linear) differentiation
    """

    def __init__(self, a, b):
        """
        Initialize the addition block.

        Args:
            a, b: The input vectors to be added
        """
        super(AdditionBlock, self).__init__()

        # Register inputs as dependencies
        self.add_dependency(a)
        self.add_dependency(b)

    def evaluate_adj_component(self, inputs, adj_inputs, block_variable, idx, prepared=None):
        """
        Compute the adjoint (reverse-mode derivative).

        For c = a + b, we have:
        - ∂J/∂a = ∂J/∂c (chain rule)
        - ∂J/∂b = ∂J/∂c (chain rule)

        Args:
            inputs: The input values at which to evaluate
            adj_inputs: The adjoint value from downstream (∂J/∂c)
            block_variable: The variable we're computing adjoint for
            idx: Index of the dependency

        Returns:
            The adjoint contribution for this input
        """
        # For addition, the adjoint just passes through unchanged
        # If c = a + b, then dc/da = 1, so adjoint of a is the same as adjoint of c
        print("test adjoint inputs", adj_inputs)
        return adj_inputs[0]

    def evaluate_tlm_component(self, inputs, tlm_inputs, block_variable, idx, prepared=None):
        """
        Compute the tangent linear model (forward-mode derivative).

        For c = a + b, if we perturb a → a + δa and b → b + δb,
        then c → c + δc where δc = δa + δb

        Args:
            inputs: The input values
            tlm_inputs: The tangent linear (forward-mode) values
            block_variable: The output variable
            idx: Index

        Returns:
            The tangent linear value for the output
        """
        # Get the perturbations from both inputs
        tlm_output = None

        for dep_idx, dep in enumerate(self.get_dependencies()):
            tlm_input = dep.tlm_value

            if tlm_input is not None:
                if tlm_output is None:
                    tlm_output = MyVector(tlm_input.copy())
                else:
                    tlm_output = MyVector(tlm_output + tlm_input)

        return tlm_output

    def __str__(self):
        return "Addition Block: c = a + b"


# ============================================================================
# STEP 3: Create an Overloaded Addition Function
# ============================================================================

def add_vectors(a, b):
    """
    Add two vectors and record the operation on the tape.

    This function:
    1. Performs the actual computation (c = a + b)
    2. Creates a Block to represent this operation
    3. Records everything on the tape for automatic differentiation

    Args:
        a, b: MyVector instances to add

    Returns:
        c: The result vector (a + b)
    """
    # Perform the actual computation
    c = MyVector(np.array(a) + np.array(b))

    # Create a block for this operation
    block = AdditionBlock(a, b)

    # Create a BlockVariable for the output
    c_var = OverloadedType.create_block_variable(c)
    block.add_output(c_var)

    # Record the block on the tape
    tape = get_working_tape()
    tape.add_block(block)

    # Attach the BlockVariable to the output
    c.block_variable = c_var
    return c


def get_working_tape():
    """Get or create the current tape for recording operations."""
    if not hasattr(get_working_tape, 'tape') or get_working_tape.tape is None:
        get_working_tape.tape = Tape()
    return get_working_tape.tape


# ============================================================================
# STEP 4: Example Usage and Testing
# ============================================================================

def example_forward_computation():
    """Demonstrate forward computation with tape recording."""
    print("=" * 60)
    print("FORWARD COMPUTATION")
    print("=" * 60)

    # Create input vectors
    a = MyVector([1.0, 2.0, 3.0])
    b = MyVector([4.0, 5.0, 6.0])

    print(f"a = {a}")
    print(f"b = {b}")

    # Create BlockVariables for inputs (mark them as controls)
    a.block_variable = OverloadedType.create_block_variable(a)
    b.block_variable = OverloadedType.create_block_variable(b)

    # Perform addition (this records on the tape)
    c = add_vectors(a, b)

    print(f"c = a + b = {c}")
    print()

    return a, b, c


def example_adjoint_computation():
    """Demonstrate adjoint (reverse-mode) computation."""
    print("=" * 60)
    print("ADJOINT (REVERSE-MODE) COMPUTATION")
    print("=" * 60)

    # Get the tape and reset it
    tape = get_working_tape()
    tape.clear_tape()

    # Forward computation
    a = MyVector([1.0, 2.0, 3.0])
    b = MyVector([4.0, 5.0, 6.0])
    c = add_vectors(a, b)

    # Define a simple objective: J = sum(c) = c[0] + c[1] + c[2]
    J = np.sum(c)
    print(f"Objective J = sum(c) = {J}")

    # Set the adjoint seed: dJ/dc = [1, 1, 1] (since J = sum(c))
    c.block_variable.adj_value = MyVector([1.0, 1.0, 1.0])

    # Compute adjoints by going backward through the tape
    tape.evaluate_adj()

    # Get the gradients
    dJ_da = a.block_variable.adj_value
    dJ_db = b.block_variable.adj_value

    print(f"\nGradients:")
    print(f"dJ/da = {dJ_da}")
    print(f"dJ/db = {dJ_db}")
    print(f"\nExpected: [1, 1, 1] for both (since J = sum(a+b))")
    print()


def example_tlm_computation():
    """Demonstrate tangent linear model (forward-mode) computation."""
    print("=" * 60)
    print("TANGENT LINEAR MODEL (FORWARD-MODE) COMPUTATION")
    print("=" * 60)

    # Get the tape and reset it
    tape = get_working_tape()
    tape.clear_tape()

    # Forward computation
    a = MyVector([1.0, 2.0, 3.0])
    b = MyVector([4.0, 5.0, 6.0])

    a.block_variable = OverloadedType.create_block_variable(a)
    b.block_variable = OverloadedType.create_block_variable(b)

    c = add_vectors(a, b)

    print(f"c = {c}")

    # Set tangent linear values (perturbations)
    # da = [0.1, 0.2, 0.3], db = [0.4, 0.5, 0.6]
    a.block_variable.tlm_value = MyVector([0.1, 0.2, 0.3])
    b.block_variable.tlm_value = MyVector([0.4, 0.5, 0.6])

    print(f"\nTangent directions:")
    print(f"δa = {a.block_variable.tlm_value}")
    print(f"δb = {b.block_variable.tlm_value}")

    # Compute tangent linear model by going forward through the tape
    tape.evaluate_tlm()

    # Get the result
    dc = c.block_variable.tlm_value

    print(f"\nResult:")
    print(f"δc = {dc}")
    print(f"Expected: [0.5, 0.7, 0.9] (since δc = δa + δb)")
    print()


# ============================================================================
# MAIN: Run all examples
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("PYADJOINT TUTORIAL: Vector Addition Example")
    print("=" * 60 + "\n")

    # Run examples
    tape = get_working_tape()
    set_working_tape(tape)
    example_forward_computation()
    example_adjoint_computation()
    example_tlm_computation()

    print("=" * 60)
    print("Tutorial complete!")
    print("=" * 60)