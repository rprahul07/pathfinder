-- PathFinder Database Schema

-- Create Database
CREATE DATABASE IF NOT EXISTS pathfinder;
USE pathfinder;

-- 1. Users Table
-- Stores application user accounts
CREATE TABLE IF NOT EXISTS users (
    id INT PRIMARY KEY,
    username VARCHAR(128) NOT NULL UNIQUE,
    email VARCHAR(128) NOT NULL,
    is_admin TINYINT(1) DEFAULT 0,
    hashed_password VARCHAR(255) NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 2. Token Blacklist Table
-- Used for logging out and invalidating JWT tokens
CREATE TABLE IF NOT EXISTS blacklist (
    id INT AUTO_INCREMENT PRIMARY KEY,
    token TEXT NOT NULL,
    blacklisted_on DATETIME NOT NULL
);

-- 3. Friends Table
-- Stores face embeddings for the "Close Friend Detection" feature
CREATE TABLE IF NOT EXISTS friends (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    name VARCHAR(128) NOT NULL,
    embedding LONGTEXT NOT NULL, -- Stores the 512-d float array as JSON
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_user
        FOREIGN KEY (user_id) 
        REFERENCES users(id) 
        ON DELETE CASCADE
);
