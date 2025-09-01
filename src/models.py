from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

def get_naive_bayes():
    return MultinomialNB()

def get_bayesian_logistic():
    return LogisticRegression(penalty='l2', solver='lbfgs', max_iter=1000)
