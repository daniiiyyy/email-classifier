;;;; =========================================================================
;;;; FILE NAME: email-classifier.lisp
;;;; DESCRIPTION: A Naive Bayes Semantic Email Classifier in Common Lisp
;;;; =========================================================================

;; Ensure the cl-ppcre regular expression library is loaded via Quicklisp
(ql:quickload :cl-ppcre)

;; --- 1. PACKAGE DECLARATION ---
;; Establishes an isolated namespace to avoid conflicting with the default CL-USER workspace.
(defpackage :email-classifier
  (:use :cl :cl-ppcre)
  (:export :train :classify :reset-classifier))

(in-package :email-classifier)

;; --- 2. GLOBAL KNOWLEDGE BASE STORES ---
;; Tracks total number of emails trained per category (e.g., ("Work" . 12))
(defvar *category-counts* (make-hash-table :test 'equal))

;; Tracks total words processed inside a category (e.g., ("Work" . 450))
(defvar *category-word-counts* (make-hash-table :test 'equal))

;; A nested hash table tracking word frequencies inside a category: [category][word] -> count
(defvar *word-frequencies* (make-hash-table :test 'equal))

;; A master set tracking all unique words encountered across training (Vocabulary size)
(defvar *vocabulary* (make-hash-table :test 'equal))

;; List of common filler words ("stop-words") ignored during tokenization to improve precision
(defparameter *stop-words* '("the" "a" "an" "and" "or" "but" "is" "are" "was" "were" "to" "of" "in" "for" "on" "with" "at" "by" "this" "that" "it" "you" "your" "my" "i"))

;; --- 3. TEXT PREPROCESSING PIPELINE ---
;; Cleans string text, downcases characters, removes non-alphabetic noise, splits into tokens, and filters stop-words.
(defun tokenize (text)
  (let* ((lowered (string-downcase text))
         ;; Use regex to extract words/alphanumeric contiguous blocks
         (raw-tokens (cl-ppcre:split "[^a-zA-Z0-9]+" lowered))
         (clean-tokens '()))
    (dolist (token raw-tokens)
      (when (and (not (string= token ""))
                 (not (member token *stop-words* :test #'string=)))
        (push token clean-tokens)))
    (nreverse clean-tokens)))

;; --- 4. TRAINING ENGINE ---
;; Maps input text to a target class category, incrementing corresponding dictionary parameters.
(defun train (email-text category)
  (let ((tokens (tokenize email-text)))
    ;; 1. Update overall email category count
    (setf (gethash category *category-counts*)
          (1+ (gethash category *category-counts* 0)))
    
    ;; 2. Ensure a hash table exists inside *word-frequencies* for this category
    (unless (gethash category *word-frequencies*)
      (setf (gethash category *word-frequencies*) (make-hash-table :test 'equal)))
    
    (let ((cat-table (gethash category *word-frequencies*)))
      (dolist (token tokens)
        ;; Update category-specific word instance count
        (setf (gethash token cat-table) (1+ (gethash token cat-table 0)))
        ;; Update total word counts for this category
        (setf (gethash category *category-word-counts*) (1+ (gethash category *category-word-counts* 0)))
        ;; Add to global vocabulary tracking
        (setf (gethash token *vocabulary*) t)))
    t))

;; --- 5. MATHEMATICAL INFERENCE ENGINE ---
;; Calculates log probabilities using Laplace smoothing to protect against arithmetic underflow.
(defun calculate-log-probability (tokens category vocab-size)
  (let* ((total-emails 0)
         (cat-emails (gethash category *category-counts* 0))
         (cat-words (gethash category *category-word-counts* 0))
         (cat-table (gethash category *word-frequencies*))
         (log-prob 0.0))
    
    ;; Sum up total emails across all categories
    (maphash (lambda (k v) (declare (ignore k)) (setf total-emails (+ total-emails v))) *category-counts*)
    
    ;; Prior Probability: P(Category)
    (if (> total-emails 0)
        (setf log-prob (log (/ cat-emails total-emails)))
        (setf log-prob (log 1)))
        
    ;; Conditional Probability with Laplace Smoothing: P(Word | Category)
    (dolist (token tokens)
      (let ((word-count (if cat-table (gethash token cat-table 0) 0)))
        ;; Smoothing equation: (+ word-count 1) / (+ cat-words vocab-size)
        (setf log-prob (+ log-prob (log (/ (+ word-count 1) (+ cat-words vocab-size)))))))
    log-prob))

;; Classifies text against trained boundaries and returns the category with the highest confidence score.
(defun classify (email-text)
  (let* ((tokens (tokenize email-text))
         (vocab-size (hash-table-count *vocabulary*))
         (best-category nil)
         (highest-score nil))
    
    ;; Iterate through categories to find the maximum log probability sum
    (maphash (lambda (category count)
               (declare (ignore count))
               (let ((score (calculate-log-probability tokens category vocab-size)))
                 (if (or (null highest-score) (> score highest-score))
                     (progn
                       (setf highest-score score)
                       (setf best-category category)))))
             *category-counts*)
    
    (if best-category
        (values best-category highest-score)
        (values "Unknown/Unassigned" 0.0))))

;; --- 6. STATE LIFECYCLE MANAGEMENT ---
;; Flushes the current training states from dynamic memory arrays to restart completely clean.
(defun reset-classifier ()
  (clrhash *category-counts*)
  (clrhash *category-word-counts*)
  (clrhash *word-frequencies*)
  (clrhash *vocabulary*)
  t)