-- 산업안전 모니터링 시스템 테이블 생성 SQL
-- ERD와 main.py의 쿼리를 바탕으로 다시 작성했습니다.
-- 사용: CREATE DATABASE uhs_db DEFAULT CHARACTER SET utf8mb4; USE uhs_db; 다음에 실행

CREATE TABLE users (
  id             INT AUTO_INCREMENT PRIMARY KEY,
  name           VARCHAR(50),
  email          VARCHAR(100) NOT NULL UNIQUE,
  password       VARCHAR(255),
  phone          VARCHAR(20),
  birthdate      VARCHAR(20),
  gender         VARCHAR(10),
  created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  status         VARCHAR(20),
  isAdmin        TINYINT(1) DEFAULT 0,
  face_data      LONGBLOB,
  reid_data      LONGBLOB,
  self_sim_lower FLOAT,
  facestat       VARCHAR(20)
);

CREATE TABLE attendance (
  id          INT AUTO_INCREMENT PRIMARY KEY,
  email       VARCHAR(100) NOT NULL,
  access_date DATE NOT NULL,
  UNIQUE KEY uq_attendance (email, access_date)
);

CREATE TABLE raw_logs (
  id          INT AUTO_INCREMENT PRIMARY KEY,
  user_id     VARCHAR(50),
  sensor_type VARCHAR(50),
  lat         DOUBLE,
  lon         DOUBLE,
  alt         DOUBLE,
  data_value  DOUBLE,
  reg_date    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  KEY idx_raw_logs_user_date (user_id, reg_date)
);

CREATE TABLE violations (
  id             INT AUTO_INCREMENT PRIMARY KEY,
  name           VARCHAR(100),
  violation_type VARCHAR(100),
  image_url      VARCHAR(500),
  detected_at    DATETIME
);

CREATE TABLE safety_zones (
  id         INT AUTO_INCREMENT PRIMARY KEY,
  zone_type  VARCHAR(50),
  label      VARCHAR(100),
  color      VARCHAR(20),
  path_data  TEXT,
  saved_by   VARCHAR(100),
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE construction_zone_details (
  zone_name     VARCHAR(100) PRIMARY KEY,
  base_altitude DOUBLE,
  floor_height  DOUBLE,
  start_date    DATE,
  end_date      DATE,
  created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
);
