import numpy as np
from scipy.integrate import quad
# Non-uniform probability distribution for a four-sided die
p = [0.25, 0.21, 0.25, 0.29]

P1 = [0.5, 0.5]
Q = [0.9, 0.1]



# Joint PMF for two variables X and Y
pxy = [
    [0.1, 0.2],
    [0.3, 0.4]
]

def op(x):
    return 1/np.sqrt(2*np.pi) * np.exp(-x**2/2)

# Normal (1,1)
def oq(x):
    return 1/np.sqrt(2*np.pi) * np.exp(-(x-1)**2/2)

def entropy(p):
    """
    Computes the entropy of a discrete random variable.
    
    Parameters:
        p (list or np.ndarray): Probability mass function [p1, p2, ..., pN].
                                All probabilities should be >=0 and sum to 1.
    Returns:
        float: Entropy in bits.
    """
    p = np.array(p, dtype=float)
    # Remove zero probabilities to avoid log(0)
    p = p[p > 0]
    return np.sum(-p * np.log2(p))

def jointEntropy(pxy):
    """
    Computes the joint entropy of a discrete random variable.
    
    Parameters:
        pxy (list or np.ndarray): Probability mass function [p1, p2] [.., pN].
                                All probabilities should be >=0 and sum to 1.
    Returns:
        float: Entropy in bits.
    """
    pxy = np.array(pxy, dtype=float)
    # Remove zero probabilities to avoid log(0)
    pxy = pxy[pxy > 0]
    return np.sum((-1)*pxy * np.log2(pxy))

def condEntropy(pxy):
    """
        Computes conditional entropy H(X|Y) using the formula:
    
        H(X|Y) = - sum_x sum_y p(x,y) * log2( p(x,y) / p(y) )
    
        Parameters:
        pxy: 2D list or ndarray
            Joint PMF matrix where pxy[i][j] = P(X=x_i, Y=y_j)
    
    Returns:
        float: conditional entropy H(X|Y) in bits
    """
    
    pxy = np.array(pxy, dtype=float)

    # normalize (just in case user input doesn't sum to 1 exactly)
    pxy = pxy / pxy.sum()

    # compute marginal p(y)
    py = pxy.sum(axis=0)   # sum over x -> gives p(y_j)

    H = 0.0

    # apply the formula
    for i in range(pxy.shape[0]):      # loop over x
        for j in range(pxy.shape[1]):  # loop over y
            if pxy[i, j] > 0 and py[j] > 0:
                H += pxy[i, j] * np.log2(pxy[i, j] / py[j])

    return -H


def mutual_information(pxy):
    """
    Computes mutual information I(X;Y) using:
    
        I(X;Y) = sum_x sum_y p(x,y) * log2( p(x|y) / p(x) )
    
    Parameters:
        pxy (2D list or ndarray): joint PMF matrix
    
    Returns:
        float: mutual information in bits
    """
    pxy = np.array(pxy, dtype=float)
    
    # Normalize in case sum != 1
    pxy = pxy / pxy.sum()
    
    # Marginals
    px = pxy.sum(axis=1)    # sum rows → p(x)
    py = pxy.sum(axis=0)    # sum columns → p(y)
    
    I = 0.0
    
    # Compute I(X;Y)
    for i in range(pxy.shape[0]):      # loop over x
        for j in range(pxy.shape[1]):  # loop over y
            if pxy[i, j] > 0 and px[i] > 0 and py[j] > 0:
                p_x_given_y = pxy[i, j] / py[j]
                I += pxy[i, j] * np.log2(p_x_given_y / px[i])
    
    return I


def kl_divergence_discrete(P1, Q):
    """
    Computes KL divergence D(P || Q) for discrete distributions.
    
    Parameters:
        P, Q : list or np.ndarray
            Probability mass functions. Must be same length.
    
    Returns:
        float: KL divergence in bits.
    """
    P1 = np.array(P1, dtype=float)
    Q = np.array(Q, dtype=float)
    
    # Normalize in case they are not exact PMFs
    P1 = P1 / P1.sum()
    Q = Q / Q.sum()
    
    # Only consider terms where P[i] > 0
    mask = P1 > 0
    
    # Check for invalid (Q[i] == 0 while P[i] > 0)
    if np.any(Q[mask] == 0):
        raise ValueError("KL divergence is infinite because Q has zero where P is non-zero.")
    
    return np.sum(P1[mask] * np.log2(P1[mask] / Q[mask]))


def kl_divergence_continuous(p, q, a=-10, b=10, num_points=10000):
    """
    Computes KL divergence D(P||Q) between two continuous pdfs p(x) and q(x)
    using numerical integration on the interval [a, b].

    Parameters:
        p, q : callable
            Probability density functions p(x) and q(x).
        a, b : float
            Integration limits.
        num_points : int
            Number of grid points for numerical integration (fallback option).

    Returns:
        float: KL divergence (in nats). Convert to bits if needed.
    """

    def integrand(x):
        px = p(x)
        qx = q(x)

        # Avoid division by zero or log(0)
        if px == 0:
            return 0
        if qx == 0:
            return np.inf   # KL diverges

        return px * np.log(px / qx)

    try:
        # Preferred: high-precision integration
        result, _ = quad(integrand, a, b, limit=200)
        return result

    except Exception:
        # Fallback: simple numerical grid integration
        xs = np.linspace(a, b, num_points)
        vals = []
        for x in xs:
            px = p(x)
            qx = q(x)
            if px == 0:
                vals.append(0)
            elif q(x) == 0:
                vals.append(np.inf)
            else:
                vals.append(px * np.log(px / qx))
        return np.trapezoid(vals, xs)
    

def gaussian_pdf1(x, mu1, sigma1):
    """PDF of Gaussian 1 with mean mu1 and std dev sigma1."""
    return 1/(np.sqrt(2*np.pi)*sigma1) * np.exp(-(x-mu1)**2/(2*sigma1**2))

def gaussian_pdf2(x, mu2, sigma2):
    """PDF of Gaussian 2 with mean mu2 and std dev sigma2."""
    return 1/(np.sqrt(2*np.pi)*sigma2) * np.exp(-(x-mu2)**2/(2*sigma2**2))

def kl_gaussian(mu1, sigma1, mu2, sigma2):
    return np.log(sigma2/sigma1) \
           + (sigma1**2 + (mu1-mu2)**2)/(2*sigma2**2) \
           - 0.5


KL = kl_divergence_continuous(
    lambda x: gaussian_pdf1(x, mu1=0.5, sigma1=0.9),
    lambda x: gaussian_pdf2(x, mu2=1, sigma2=1)
)


print("Entropy =", entropy(p), "bits")
print("Joint entropy H(X,Y) =", jointEntropy(pxy), "bits")
print("H(X|Y) =", condEntropy(pxy), "bits")
print("I(X;Y) =", mutual_information(pxy), "bits")
print("KL(P||Q) =", kl_divergence_discrete(P1, Q), "bits")
print("KL(P||Q) =", kl_divergence_continuous(op, oq),"nats")
print("KL divergence =", KL, "nats")
print("KL divergence closed-form =", kl_gaussian(0.5, 0.9, 1, 1), "nats") 